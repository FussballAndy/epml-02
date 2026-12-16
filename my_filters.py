"""
Selection filters for the data pipeline (nanochat/datapipe.py calls them as filter(document, record) -> keep?).
Referenced from data configs as "my_filters:<function>". A filter may only keep or drop whole documents.

codeparrot_near_dedup: streaming MinHash near-deduplication of CodeParrot, with the parameters of our analysis
(docs/near_dedup_analysis.md, scripts/near_dedup_analysis.py): word 5-gram shingles, 112 MinHash values
(datasketch, seed 1), LSH with 14 bands x 8 rows. A document is DROPPED if an earlier KEPT document is a near
duplicate: an LSH candidate whose MinHash-estimated Jaccard similarity is >= 0.75. Only kept documents enter the
index, so there is no chaining: a document is never dropped because it resembles an already dropped one.
Deterministic (fixed seed, documents arrive in a fixed order), so the source fingerprint is reproducible.
No model is used: data_flops = 0.

cqf_<tier>_k<k>: classifier-based quality filtering of FineWeb (docs/cqf_experiment.md, scripts/cqf.py): keeps the top
k% of the documents by the score of a logistic regression (HQ = FineMath + CodeParrot). The scores are computed
beforehand, in GPU batches, by `python -m scripts.cqf score --tier <tier>`; the filter looks up its keep-mask.
The classifier's FLOPs are declared as data_flops in configs/data/cqf.json.

fits_sft_row: keeps an SFT conversation only if it fits completely in one SFT row of 1025 tokens (SFT code ablation,
docs/sft_code_rl_ablation.md D1; used by configs/data/sft_code.json for magicoder_fit). No model: data_flops = 0.
"""
import os

import numpy as np
from datasketch import MinHashLSH

from nanochat.common import get_base_dir
from nanochat.datapipe import doc_key
from scripts.near_dedup_analysis import NUM_PERM, BANDS, ROWS, signature, lean

THRESHOLD = 0.75


class _StreamingNearDedup:
    def __init__(self, threshold=THRESHOLD):
        self.threshold = threshold
        self.lsh = MinHashLSH(num_perm=NUM_PERM, params=(BANDS, ROWS))
        self.kept = []  # signatures of the kept documents, indexed by their LSH key
        self.seen = self.dropped = 0

    def __call__(self, text):
        sig = signature(text)
        m = lean(sig)
        self.seen += 1
        for key in self.lsh.query(m):
            if (self.kept[key] == sig).mean() >= self.threshold:
                self.dropped += 1
                if self.seen % 50000 == 0:
                    self.report()
                return False
        self.lsh.insert(len(self.kept), m, check_duplication=False)
        self.kept.append(sig)
        if self.seen % 50000 == 0:
            self.report()
        return True

    def report(self):
        print(f"[near-dedup] {self.seen:,} documents seen, {self.dropped:,} dropped "
              f"({self.dropped / max(1, self.seen):.2%})", flush=True)


_codeparrot = None


def codeparrot_near_dedup(document, record):
    """Keep a CodeParrot file unless an earlier kept file is a near-duplicate (estimated Jaccard >= 0.75)."""
    global _codeparrot
    if _codeparrot is None:
        _codeparrot = _StreamingNearDedup()
    return _codeparrot(document if isinstance(document, str) else str(document))


class _KeepMask:
    """Looks up a precomputed keep-mask by the position of the document in the stream. The mask holds a hash of every
    `check_every`-th document, so documents in another order, or another number of shards, stop the build."""

    def __init__(self, tier, k):
        self.tier, self.k, self.mask = tier, k, None

    def load(self):
        # a mask committed to the repository (needed for a submission) takes precedence over the locally computed one
        paths = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "cqf", f"{self.tier}_k{self.k}.npz"),
                 os.path.join(get_base_dir(), "cqf", self.tier, f"keep_k{self.k}.npz")]
        path = next((p for p in paths if os.path.exists(p)), None)
        if path is None:
            raise FileNotFoundError(f"No CQF mask at {paths}: run python -m scripts.cqf score --tier {self.tier}")
        z = np.load(path)
        self.n, self.every, self.keys = int(z["n_docs"]), int(z["check_every"]), z["check_keys"]
        self.mask, self.pos = np.unpackbits(z["keep"], count=self.n).astype(bool), 0
        print(f"[cqf] {path}: keeps {self.mask.sum():,} of {self.n:,} documents", flush=True)

    def __call__(self, document, record):
        if self.mask is None:
            self.load()
        i = self.pos % self.n  # a second source built in the same process starts again at document 0
        self.pos += 1
        if i % self.every == 0 and int(doc_key(document)[:16], 16) != int(self.keys[i // self.every]):
            raise RuntimeError(f"CQF mask {self.tier}_k{self.k}: document {self.pos - 1:,} is not the one that was scored. "
                               f"The mask belongs to other shards or another order: rerun scripts/cqf.py score")
        return bool(self.mask[i])


cqf_minilm256_k50 = _KeepMask("minilm256", 50)
cqf_minilm256_k25 = _KeepMask("minilm256", 25)
cqf_minilm256_k10 = _KeepMask("minilm256", 10)
cqf_hash_k25 = _KeepMask("hash", 25)


# -----------------------------------------------------------------------------
# fits_sft_row: keep an SFT conversation only if it fits COMPLETELY in one SFT row. chat_sft truncates every
# conversation to max_seq_len + 1 = 1025 tokens (the d12 context), so a longer one is trained on as a prefix: an answer
# cut off mid-program that never reaches <|assistant_end|>. For Magicoder this is 3,756 of 37,784 conversations (9.9%,
# scripts/sft_token_stats.py). Rendering is exactly chat_sft's (tokenizer.render_conversation). No model: data_flops = 0.

SFT_ROW_CAPACITY = 1024 + 1
_tokenizer = None


def fits_sft_row(document, record):
    global _tokenizer
    if _tokenizer is None:
        from nanochat.tokenizer import get_tokenizer
        _tokenizer = get_tokenizer()
    ids, _ = _tokenizer.render_conversation(document, max_tokens=10 * SFT_ROW_CAPACITY)
    return len(ids) < SFT_ROW_CAPACITY # sft_token_stats counts len(ids) >= capacity as truncated
