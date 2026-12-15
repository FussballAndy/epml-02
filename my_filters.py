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
"""
import numpy as np
from datasketch import MinHashLSH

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
