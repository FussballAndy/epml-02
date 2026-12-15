"""
Classifier-based quality filtering (CQF) of FineWeb. Design and decisions: docs/cqf_experiment.md.
Method of Nait Saada et al. (ICML 2026), "Removing Noise, not Finding Gold" (first version: "The Data-Quality
Illusion: Rethinking Classifier-Based Quality Filtering for LLM Pretraining"): embed documents, train an L2-regularized logistic regression on n high-quality (HQ) and n low-quality
(LQ) embeddings, score every LQ document with s(x) = P(HQ | x), keep the top fraction k of the LQ set.
  HQ = built 'finemath' + 'codeparrot' (half each)      LQ = FineWeb, the raw shards of 'fineweb_6'

    python -m scripts.cqf self-test              # CPU, no downloads: scores -> mask -> real pipeline on synthetic data
    python -m scripts.cqf check-flops            # the declared FLOP formula against torch's flop counter
    python -m scripts.cqf analyze                # compare the classifier tiers on a sample -> results/cqf_analysis.{json,md}
    python -m scripts.cqf score --tier minilm256 # score all of FineWeb -> $NANOCHAT_BASE_DIR/cqf/<tier>/ (masks, meta.json)
    python -m scripts.cqf config                 # -> configs/data/cqf.json (with the measured data_flops), configs/mixtures/cqf_*.json
    python -m scripts.cqf report                 # results of the LLM runs -> results/cqf_report.md

The pipeline calls a filter on one document at a time, which rules out GPU batches. So `score` runs first and writes,
for every k, a keep-mask over the non-empty raw documents in the order in which the pipeline reads them; the filters
in my_filters.py only look it up. Every CHECK_EVERY-th document is hashed, so a misaligned mask is an error.
C_data = 2 x active parameters (embedding tables excluded) x tokens scored (README §8), training documents included.
"""
import os
import json
import time
import queue
import argparse
import threading
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

from nanochat.common import get_base_dir
from nanochat.datapipe import doc_key
from nanochat.dataset import list_parquet_files

_MINILM = dict(kind="sbert", repo="sentence-transformers/all-MiniLM-L6-v2", revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
_MPNET = dict(kind="sbert", repo="sentence-transformers/all-mpnet-base-v2", revision="e8c3b32edf5434bc2275fc9bab85f82640a19130")
TIERS = {  # cheapest first. Every tier reads the first `chars` characters, the sBert tiers at most `max_tokens` tokens of them
    "hash": dict(kind="hash", features=2**18, chars=2048),   # hashed word 1-2-grams, no neural network
    "minilm64": dict(**_MINILM, max_tokens=64, chars=512),
    "minilm256": dict(**_MINILM, max_tokens=256, chars=2048),  # the reference: the paper's sBert, p = 384
    "mpnet256": dict(**_MPNET, max_tokens=256, chars=2048),
}
REFERENCE = "minilm256"
HQ_SOURCES, LQ_SOURCE, NUM_SHARDS = ["finemath", "codeparrot"], "fineweb_6", 6
N_TRAIN, N_EVAL = 20_000, 5_000   # documents per class: classifier training; held-out (chooses C) and test, each
KS = [50, 25, 10]                 # selection fractions k, in percent
C_GRID = np.logspace(-2, 4, 7)    # inverse L2 strengths; the best held-out accuracy wins, as in the paper
CHECK_EVERY = 1000
ARMS = [("minilm256", 50), ("minilm256", 25), ("minilm256", 10), ("hash", 25)]  # the LLM runs
BASELINE_TAG, TAG_PREFIX = "d8_mix_A", "d8_cqf_"
BPB_SOURCES = ["fineweb_6", "finemath", "codeparrot"]


def arm_name(tier, k):
    return f"{tier}_k{k}"


def cqf_dir(tier):
    return os.path.join(get_base_dir(), "cqf", tier)


def key64(text):
    """First 64 bits of the pipeline's document identity (whitespace-insensitive SHA-1)."""
    return np.uint64(int(doc_key(text)[:16], 16))

# -----------------------------------------------------------------------------
# Embedders: embed(texts) -> matrix [n, p], counting the FLOPs to declare in self.flops


class HashEmbedder:
    """Hashed word 1-2-gram counts, L2-normalized. The only model is the linear classifier: 2 FLOPs per nonzero."""

    def __init__(self, features, chars, **_):
        from sklearn.feature_extraction.text import HashingVectorizer
        self.vec = HashingVectorizer(n_features=features, ngram_range=(1, 2), norm="l2", dtype=np.float32)
        self.chars, self.flops, self.tokens = chars, 0.0, 0

    def embed(self, texts):
        X = self.vec.transform([t[:self.chars] for t in texts])
        self.flops += 2.0 * X.nnz
        self.tokens += X.nnz
        return X


def active_params(model):
    """Parameters used in matrix multiplications: everything but lookup tables (as in the course's FLOP rules)."""
    import torch.nn as nn
    tables = {id(p) for m in model.modules() if isinstance(m, nn.Embedding) for p in m.parameters()}
    return sum(p.numel() for p in model.parameters() if id(p) not in tables)


class SbertEmbedder:
    """Sentence-BERT: mean pooling over tokens, then L2 normalization (what sentence-transformers does)."""

    def __init__(self, repo, revision, max_tokens, chars, device=None, batch_tokens=2**17, **_):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
        self.model = AutoModel.from_pretrained(repo, revision=revision, add_pooling_layer=False, dtype=torch.float32)
        self.model = self.model.eval().to(self.device)
        self.max_tokens, self.chars, self.batch_tokens = max_tokens, chars, batch_tokens
        self.params, self.flops, self.tokens = active_params(self.model), 0.0, 0

    def tokenize(self, texts):
        return self.tokenizer([t[:self.chars] for t in texts], truncation=True, max_length=self.max_tokens)["input_ids"]

    def embed_ids(self, ids):
        torch = self.torch
        lens = np.array([len(i) for i in ids])
        order = np.argsort(-lens, kind="stable")  # batches of similar length: little padding
        out, i = None, 0
        while i < len(order):
            longest = int(lens[order[i]])
            rows = order[i:i + max(1, self.batch_tokens // longest)]
            x = np.full((len(rows), longest), self.tokenizer.pad_token_id, dtype=np.int64)
            for r, j in enumerate(rows):
                x[r, :lens[j]] = ids[j]
            x = torch.from_numpy(x).to(self.device)
            mask = torch.arange(longest, device=self.device)[None] < torch.from_numpy(lens[rows]).to(self.device)[:, None]
            with torch.inference_mode(), torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                h = self.model(input_ids=x, attention_mask=mask.long()).last_hidden_state
            h = h.float() * mask[..., None]
            e = torch.nn.functional.normalize(h.sum(1) / mask.sum(1, keepdim=True), dim=1).cpu().numpy()
            if out is None:
                out = np.empty((len(ids), e.shape[1]), dtype=np.float32)
            out[rows] = e
            i += len(rows)
        n = int(lens.sum())
        self.tokens += n
        self.flops += 2.0 * self.params * n + 2.0 * out.shape[1] * len(ids)  # encoder + linear classifier
        return out

    def embed(self, texts, chunk=16384):
        return np.concatenate([self.embed_ids(self.tokenize(texts[i:i + chunk])) for i in range(0, len(texts), chunk)])


def make_embedder(tier):
    spec = {k: v for k, v in TIERS[tier].items() if k != "kind"}
    return HashEmbedder(**spec) if TIERS[tier]["kind"] == "hash" else SbertEmbedder(**spec)

# -----------------------------------------------------------------------------
# The classifier


def sample_docs(source, n, seed):
    """n random documents of the train split of a built source (so: decontaminated, and not in its val split). The
    pipeline shuffled them, so up to 256 documents from each of many random row groups are a random sample."""
    groups = [(p, g) for p in list_parquet_files(source, "train") for g in range(pq.ParquetFile(p).num_row_groups)]
    assert groups, f"source '{source}' is not built (python -m scripts.prepare_data --config configs/data/full_budget.json)"
    rng, docs = np.random.default_rng(seed), []
    for i in rng.permutation(len(groups)):
        path, g = groups[i]
        rows = pq.ParquetFile(path).read_row_group(g, columns=["text"]).column(0).to_pylist()
        docs.extend(rows[j] for j in rng.permutation(len(rows))[:max(256, -(-n // len(groups)))])
        if len(docs) >= n:
            return docs[:n]
    raise ValueError(f"source '{source}' has too few documents for a sample of {n}")


def classifier_docs(n_train, n_eval):
    """{split: (texts, labels, origins)}; every prefix of the train HQ and LQ documents is itself a balanced sample."""
    total = n_train + 2 * n_eval
    parts = [sample_docs(s, -(-total // len(HQ_SOURCES)), seed=10 + i) for i, s in enumerate(HQ_SOURCES)]
    hq = [(d, s) for group in zip(*parts) for d, s in zip(group, HQ_SOURCES)][:total]  # alternate the HQ sources
    lq = [(d, LQ_SOURCE) for d in sample_docs(LQ_SOURCE, total, seed=1)]
    out, start = {}, 0
    for split, n in [("train", n_train), ("heldout", n_eval), ("test", n_eval)]:
        rows = [(d, y, s) for h, l in zip(hq[start:start + n], lq[start:start + n]) for (d, s), y in ((h, 1), (l, 0))]
        out[split] = ([r[0] for r in rows], np.array([r[1] for r in rows]), np.array([r[2] for r in rows]))
        start += n
    return out


def fit_classifier(X, y, X_held, y_held):
    """L2-regularized logistic regression; the strength maximizes held-out accuracy (ties: the stronger one)."""
    from sklearn.linear_model import LogisticRegression
    best = None
    for C in C_GRID:
        clf = LogisticRegression(C=C, max_iter=2000).fit(X, y)  # L2 is scikit-learn's default penalty
        acc = clf.score(X_held, y_held)
        if best is None or acc > best[1]:
            best = (clf, acc, float(C))
    return best


def train(embedder, docs):
    """Embed the classifier's documents and fit it. Returns (classifier, info, embeddings)."""
    emb = {split: embedder.embed(texts) for split, (texts, _, _) in docs.items()}
    clf, held_acc, C = fit_classifier(emb["train"], docs["train"][1], emb["heldout"], docs["heldout"][1])
    pred, (_, y, origin) = clf.predict(emb["test"]), docs["test"]
    info = {"n_per_class": int(len(docs["train"][0]) // 2), "C": C, "heldout_accuracy": float(held_acc),
            "test_accuracy": float((pred == y).mean()),
            "test_accuracy_by_source": {str(s): float((pred == y)[origin == s].mean()) for s in np.unique(origin)}}
    return clf, info, emb


def top_k(logits, k, eligible=None):
    """Boolean mask of the top k percent of the eligible documents, by logit (ties: the earlier document)."""
    eligible = np.ones(len(logits), bool) if eligible is None else eligible
    idx = np.nonzero(eligible)[0]
    keep = np.zeros(len(logits), bool)
    keep[idx[np.argsort(-logits[idx], kind="stable")[:round(len(idx) * k / 100)]]] = True
    return keep

# -----------------------------------------------------------------------------
# score: all of FineWeb, in the order of the pipeline


def raw_docs(num_shards):
    """(text, token_count) of every non-empty raw document, exactly as build_source iterates over them."""
    from scripts.prepare_data import SOURCES, _parquet_reader
    reg = SOURCES["fineweb"]
    raw = os.path.join(get_base_dir(), "raw", reg["repo"].replace("/", "--"), reg["config"], reg["split"])
    for i in range(num_shards):
        path = os.path.join(raw, f"{i:05d}.parquet")
        assert os.path.exists(path), f"{path} not found: build '{LQ_SOURCE}' first"
        for r in _parquet_reader(path, ["text", "token_count"])():
            if r["text"] is not None and r["text"].strip():  # build_source drops the others before the filter
                yield r["text"], r["token_count"]


def chunks(it, size):
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) == size:
            yield buf
            buf = []
    if buf:
        yield buf


def prefetch(it, depth=4):
    """Run a generator in a thread, so that reading and tokenizing overlap with the GPU."""
    q, end = queue.Queue(depth), object()

    def work():
        try:
            for x in it:
                q.put(x)
            q.put(end)
        except BaseException as e:  # raise it in the main thread
            q.put(e)
    threading.Thread(target=work, daemon=True).start()
    while (x := q.get()) is not end:
        if isinstance(x, BaseException):
            raise x
        yield x


_WORKER = {}

def _hash_init(tier, coef, intercept):
    _WORKER.update(emb=make_embedder(tier), coef=coef, intercept=intercept)


def _hash_score(batch):
    emb = _WORKER["emb"]
    before = emb.flops
    texts = [t for t, _ in batch]
    logits = emb.embed(texts) @ _WORKER["coef"] + _WORKER["intercept"]
    return logits, [key64(t) for t in texts], [n for _, n in batch], emb.flops - before


def score_stream(tier, embedder, coef, intercept, docs, workers):
    """Yields (logits, document keys, token counts, flops) per chunk, in order."""
    if TIERS[tier]["kind"] == "hash":
        with Pool(workers, _hash_init, (tier, coef, intercept)) as pool:
            yield from pool.imap(_hash_score, chunks(docs, 4096))
        return

    def prepared():
        for batch in chunks(docs, 16384):
            texts = [t for t, _ in batch]
            yield embedder.tokenize(texts), [key64(t) for t in texts], [n for _, n in batch]
    for ids, keys, counts in prefetch(prepared()):
        before = embedder.flops
        yield embedder.embed_ids(ids) @ coef + intercept, keys, counts, embedder.flops - before


def score(tier, n_train=N_TRAIN, n_eval=N_EVAL, num_shards=NUM_SHARDS, workers=None, force=False):
    out = cqf_dir(tier)
    settings = {"tier": tier, "tier_spec": TIERS[tier], "hq": HQ_SOURCES, "lq": LQ_SOURCE, "num_shards": num_shards,
                "n_train": n_train, "n_eval": n_eval, "ks": KS}
    meta_path = os.path.join(out, "meta.json")
    if os.path.exists(meta_path) and not force:
        meta = json.load(open(meta_path))
        if meta["settings"] == settings:
            print(f"[{tier}] already scored ({out}), skipping (--force to redo)")
            return meta
    t0 = time.time()
    embedder = make_embedder(tier)
    clf, info, _ = train(embedder, classifier_docs(n_train, n_eval))
    train_flops = embedder.flops
    coef, intercept = clf.coef_[0].astype(np.float32), float(clf.intercept_[0])
    print(f"[{tier}] classifier: {info} ({time.time() - t0:.0f}s)", flush=True)

    t0, logits, keys, counts, flops, n = time.time(), [], [], [], 0.0, 0
    workers = workers or len(os.sched_getaffinity(0))
    for lo, ke, co, fl in score_stream(tier, embedder, coef, intercept, raw_docs(num_shards), workers):
        logits.append(np.asarray(lo, dtype=np.float32)); keys.append(np.array(ke, dtype=np.uint64))
        counts.append(np.array(co, dtype=np.int64))
        flops += fl
        if (n + len(lo)) // 500_000 > n // 500_000:
            print(f"[{tier}] {n + len(lo):,} documents scored ({time.time() - t0:.0f}s)", flush=True)
        n += len(lo)
    logits, keys, counts = np.concatenate(logits), np.concatenate(keys), np.concatenate(counts)
    assert np.isfinite(logits).all(), "non-finite scores"

    # the val documents of LQ_SOURCE never enter a CQF source: they stay a clean validation set for every run
    val = [key64(t) for p in list_parquet_files(LQ_SOURCE, "val") for t in pq.ParquetFile(p).read(columns=["text"]).column(0).to_pylist()]
    eligible = ~np.isin(keys, np.array(val, dtype=np.uint64))
    os.makedirs(out, exist_ok=True)
    if os.path.exists(meta_path):
        os.remove(meta_path)
    np.save(os.path.join(out, "logits.npy"), logits)
    np.savez(os.path.join(out, "classifier.npz"), coef=coef, intercept=intercept)
    meta = {"settings": settings, "classifier": info, "n_docs": len(logits), "val_docs_excluded": int((~eligible).sum()),
            "data_flops": train_flops + flops, "data_flops_training": train_flops, "seconds": time.time() - t0, "k": {}}
    for k in KS:
        keep = top_k(logits, k, eligible)
        np.savez_compressed(os.path.join(out, f"keep_k{k}.npz"), keep=np.packbits(keep), n_docs=len(keep),
                            check_every=CHECK_EVERY, check_keys=keys[::CHECK_EVERY])
        cut = float(logits[keep].min())
        meta["k"][str(k)] = {"docs": int(keep.sum()), "tokens": int(counts[keep].sum()), "token_share": float(counts[keep].sum() / counts.sum()),
                             "min_logit": cut, "min_score": float(1 / (1 + np.exp(-cut)))}
        print(f"[{tier}] k={k}%: {meta['k'][str(k)]}")
    json.dump(meta, open(meta_path, "w"), indent=1)  # last: its presence means "complete"
    print(f"[{tier}] {len(logits):,} documents in {meta['seconds']:.0f}s, C_data = {meta['data_flops']:.3e} FLOPs -> {out}")
    return meta

# -----------------------------------------------------------------------------
# analyze: how much compute does the classifier need?


def analyze(tiers, pool_docs, n_grid):
    from scipy.stats import spearmanr
    docs = classifier_docs(max(n_grid + [N_TRAIN]), N_EVAL)
    known = {key64(t) for t, s in zip(docs["train"][0], docs["train"][2]) if s == LQ_SOURCE}
    pool = [t for t in sample_docs(LQ_SOURCE, pool_docs, seed=2) if key64(t) not in known]
    nchars = np.array([len(t) for t in pool])
    report, logits = {"pool_docs": len(pool), "ks": KS, "tiers": {}}, {}
    for tier in tiers:
        emb = make_embedder(tier)
        full = {split: emb.embed(texts) for split, (texts, _, _) in docs.items()}
        f0, t0 = emb.flops, time.time()
        P = emb.embed(pool)
        seconds, pool_flops = time.time() - t0, emb.flops - f0
        (_, y, _), (_, yh, _), (_, yt, origin) = docs["train"], docs["heldout"], docs["test"]
        curve = {}
        for n in sorted(set(n_grid + [N_TRAIN])):  # documents alternate HQ, LQ: the first 2n are n of each class
            clf, held, C = fit_classifier(full["train"][:2 * n], y[:2 * n], full["heldout"], yh)
            ok = clf.predict(full["test"]) == yt
            curve[n] = {"C": C, "heldout_accuracy": float(held), "test_accuracy": float(ok.mean()), "logits": clf.decision_function(P),
                        "by_source": {str(s): float(ok[origin == s].mean()) for s in np.unique(origin)}}
        ref = curve[N_TRAIN]["logits"]
        logits[tier] = ref
        for c in curve.values():  # does a smaller n select the same documents?
            lo = c.pop("logits")
            c["overlap_with_n_default"] = {k: float(top_k(lo, k)[top_k(ref, k)].mean()) for k in KS}
        order = np.argsort(ref)
        report["tiers"][tier] = {
            "flops_per_doc": pool_flops / len(pool), "seconds_pool": seconds, "by_n": curve,
            "spearman_score_length": float(spearmanr(ref, nchars)[0]),
            "median_chars": {"all": float(np.median(nchars)), **{f"top{k}": float(np.median(nchars[top_k(ref, k)])) for k in KS}},
            "examples_by_decile": {d: [" ".join(pool[order[int((d - f) * len(order) / 10)]].split())[:300] for f in (0.7, 0.3)]
                                   for d in range(1, 11)}}  # 1 = lowest scores, 10 = highest
        print(f"[{tier}] done: {seconds:.0f}s for {len(pool):,} documents", flush=True)
        del emb, full, P
    report["overlap"] = {k: {a: {b: float(top_k(logits[a], k)[top_k(logits[b], k)].mean()) for b in tiers} for a in tiers} for k in KS}

    n_all = 6_275_704  # raw documents of fineweb_6 (docs/report_requirements.md)
    lines = [f"Classifier tiers on {len(pool):,} FineWeb documents, n = {N_TRAIN:,} per class. Random selection would overlap by k.", "",
             "| Tier | C_data for 6 shards | of B | Test accuracy | " + " | ".join(HQ_SOURCES + [LQ_SOURCE]) + " | Spearman(score, length) | s per 1M docs | "
             + " | ".join(f"overlap with {REFERENCE}, k={k}%" for k in KS) + " |", "|" + "---|" * (6 + len(HQ_SOURCES) + 1 + len(KS))]
    for t in tiers:
        r, c = report["tiers"][t], report["tiers"][t]["by_n"][N_TRAIN]
        fl = r["flops_per_doc"] * n_all
        over = [f"{report['overlap'][k][t][REFERENCE]:.0%}" if REFERENCE in tiers else "–" for k in KS]
        lines.append(f"| {t} | {fl:.2e} | {fl / 3e18:.3%} | {c['test_accuracy']:.2%} | " + " | ".join(f"{c['by_source'][s]:.2%}" for s in HQ_SOURCES + [LQ_SOURCE])
                     + f" | {r['spearman_score_length']:+.2f} | {1e6 * r['seconds_pool'] / len(pool):.0f} | " + " | ".join(over) + " |")
    ns = sorted(report["tiers"][tiers[0]]["by_n"])
    lines += ["", f"Test accuracy by n (in brackets: overlap of the top 25% with n = {N_TRAIN:,})", "", "| Tier | " + " | ".join(f"n={n:,}" for n in ns) + " |",
              "|" + "---|" * (1 + len(ns))]
    for t in tiers:
        b = report["tiers"][t]["by_n"]
        lines.append(f"| {t} | " + " | ".join(f"{b[n]['test_accuracy']:.2%} ({b[n]['overlap_with_n_default'][25]:.0%})" for n in ns) + " |")
    os.makedirs("results", exist_ok=True)
    json.dump(report, open("results/cqf_analysis.json", "w"), indent=1)
    open("results/cqf_analysis.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return report

# -----------------------------------------------------------------------------
# config and report


def write_configs():
    data = json.load(open("configs/data/full_budget.json"))
    data["comment"] = ("Data of the CQF experiment (docs/cqf_experiment.md), WRITTEN BY `python -m scripts.cqf config`: full_budget.json "
                       "plus FineWeb filtered by a quality classifier. Needs the masks of `python -m scripts.cqf score`.")
    for tier, k in ARMS:
        meta = json.load(open(os.path.join(cqf_dir(tier), "meta.json")))
        name = arm_name(tier, k)
        data["pretrain"][f"fineweb_cqf_{name}"] = {
            "registry": "fineweb", "num_shards": meta["settings"]["num_shards"], "filter": f"my_filters:cqf_{name}", "data_flops": meta["data_flops"],
            "notes": f"CQF: top {k}% by an L2 logistic regression on '{tier}' embeddings, HQ = {'+'.join(HQ_SOURCES)}. data_flops = one full "
                     f"scoring pass, shared by all k of this classifier"}
        json.dump({"comment": f"CQF experiment (docs/cqf_experiment.md): full_budget.json with fineweb_6 replaced by its top {k}% under '{tier}'.",
                   "sources": {f"fineweb_cqf_{name}": 0.5, "finemath": 0.3, "codeparrot": 0.2}}, open(f"configs/mixtures/cqf_{name}.json", "w"), indent=1)
    json.dump(data, open("configs/data/cqf.json", "w"), indent=1)
    print("written: configs/data/cqf.json and configs/mixtures/cqf_{" + ",".join(arm_name(*a) for a in ARMS) + "}.json")


def report_runs():
    bpb_path = "results/cqf_bpb.json"
    bpb = json.load(open(bpb_path))["bpb"] if os.path.exists(bpb_path) else {}
    subsets = ["arithmetic", "gsm8k_easy", "python_math", "mbpp_easy"]
    lines = ["| Run | k | C_data | FineWeb tokens kept | " + " | ".join(subsets) + " | Score | Δ | " + " | ".join(f"bpb {s}" for s in BPB_SOURCES) + " |",
             "|" + "---|" * (6 + len(subsets) + len(BPB_SOURCES))]
    base = None
    for tag, tier, k in [(BASELINE_TAG, None, 100)] + [(TAG_PREFIX + arm_name(t, k), t, k) for t, k in ARMS]:
        path = f"results/{tag}_sft.json"
        if not os.path.exists(path):
            lines.append(f"| {tag} | {k}% | no result ({path}) |")
            continue
        s = json.load(open(path))["summary"]
        final = 100 * s["final_score"]
        base = final if tier is None else base
        acc = {name.split("/")[-1]: 100 * v["accuracy"] for name, v in s["subsets"].items()}
        meta = json.load(open(os.path.join(cqf_dir(tier), "meta.json"))) if tier else None
        b = bpb.get(f"base:{tag}", {})
        lines.append(f"| {tag} | {k}% | {meta['data_flops'] if meta else 0:.2e} | {format(meta['k'][str(k)]['tokens'] / 1e9, '.2f') + 'B' if meta else 'all'} | "
                     + " | ".join(f"{acc[x]:.1f}" for x in subsets) + f" | {final:.1f} | "
                     + (f"{final - base:+.1f}" if tier and base is not None else "–") + " | "
                     + " | ".join(f"{b[x]:.4f}" if x in b else "–" for x in BPB_SOURCES) + " |")
    lines += ["", "Score differences below 3 points are inconclusive (docs/cqf_experiment.md, decision rule). Bpb: lower is better."]
    os.makedirs("results", exist_ok=True)
    open("results/cqf_report.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

# -----------------------------------------------------------------------------
# checks


def check_flops(tiers):
    """Declared formula (README: 2 x active params x tokens) against the operations that torch counts."""
    from torch.utils.flop_counter import FlopCounterMode
    words = "the model reads a page of text about numbers and code and then scores its quality".split()
    texts = [" ".join(np.random.default_rng(i).choice(words, 400)) for i in range(16)]  # all longer than max_tokens
    for tier in tiers:
        if TIERS[tier]["kind"] != "sbert":
            continue
        emb = SbertEmbedder(**{k: v for k, v in TIERS[tier].items() if k != "kind"}, device="cpu")
        emb.model.set_attn_implementation("eager")  # torch does not count its fused CPU attention
        with FlopCounterMode(display=False) as fc:
            emb.embed(texts)
        print(f"{tier}: {emb.params:,} active params, {emb.tokens} tokens | declared {emb.flops:.3e} | counted {fc.get_total_flops():.3e} "
              f"| counted/declared {fc.get_total_flops() / emb.flops:.3f} (the README's formula leaves out the attention products)")


def self_test():
    """score -> mask -> the real pipeline, on synthetic documents whose true ranking is known ('hash' tier)."""
    import shutil
    import tempfile
    from nanochat.datapipe import build_source
    from scripts.prepare_data import SOURCES, _parquet_reader
    import pyarrow as pa
    tmp = tempfile.mkdtemp(prefix="cqf_selftest_")
    os.environ["NANOCHAT_BASE_DIR"] = tmp
    try:
        rng = np.random.default_rng(0)
        good, bad = [f"good{i}" for i in range(300)], [f"bad{i}" for i in range(300)]
        def text(q, uid):  # a fraction q of the words is "good"
            return " ".join([uid] + [str(rng.choice(good if rng.random() < q else bad)) for _ in range(60)])
        reg = SOURCES["fineweb"]
        raw = os.path.join(tmp, "raw", reg["repo"].replace("/", "--"), reg["config"], reg["split"])
        os.makedirs(raw)
        def write(path, rows):
            pq.write_table(pa.Table.from_pylist(rows, schema=pa.schema([("text", pa.string()), ("token_count", pa.int64())])), path)
        shards = []
        for s in range(2):
            rows = [{"text": text(rng.random() * 0.6, f"lq{s}x{i}"), "token_count": 61} for i in range(3000)]
            for i in (0, 7, 1500):  # empty documents must not shift the mask
                rows[i]["text"] = ["", "  \n", None][i % 3]
            write(os.path.join(raw, f"{s:05d}.parquet"), rows)
            shards.append(rows)

        def parts(d=raw):
            return [({"file": f"{s}"}, _parquet_reader(os.path.join(d, f"{s:05d}.parquet"), ["text", "token_count"])) for s in range(2)]
        build = lambda name, p, **spec: build_source(name, "pretrain", {"registry": "fineweb", "val_docs": 100, **spec}, p, lambda r: r["text"],
                                                     ["data/val"], num_workers=2, log=lambda *_: None)
        build(LQ_SOURCE, parts())
        for h in HQ_SOURCES:
            docs = [{"text": text(0.9, f"{h}{i}")} for i in range(1500)]
            build(h, [({"file": h}, lambda docs=docs: docs)])

        meta = score("hash", n_train=500, n_eval=200, num_shards=2, workers=2)
        texts = [r["text"] for rows in shards for r in rows if r["text"] and r["text"].strip()]
        logits = np.load(os.path.join(cqf_dir("hash"), "logits.npy"))
        assert len(logits) == len(texts) == meta["n_docs"] == 5994
        val = set(t for p in list_parquet_files(LQ_SOURCE, "val") for t in pq.ParquetFile(p).read().column(0).to_pylist())
        assert meta["val_docs_excluded"] == len(val) == 100
        quality = np.array([t.count("good") for t in texts])
        corr = np.corrcoef(logits, quality)[0, 1]
        assert corr > 0.9, corr

        def content(name):
            return sorted(t for sp in ("train", "val") for p in list_parquet_files(name, sp) for t in pq.ParquetFile(p).read().column(0).to_pylist())
        ranked = sorted((i for i, t in enumerate(texts) if t not in val), key=lambda i: (-logits[i], i))
        expected = sorted(texts[i] for i in ranked[:round(0.25 * len(ranked))])
        a = build("cqf_a", parts(), filter="my_filters:cqf_hash_k25")
        assert content("cqf_a") == expected, "the pipeline did not keep exactly the top 25%"
        first = [o["content_sha256"] for o in a["outputs"]]
        shutil.rmtree(os.path.join(tmp, "data", "cqf_a"))
        b = build("cqf_a", parts(), filter="my_filters:cqf_hash_k25")  # the same filter again, in the same process
        assert a["fingerprint"] == b["fingerprint"] and first == [o["content_sha256"] for o in b["outputs"]]

        other = os.path.join(tmp, "shuffled")  # documents in another order than the mask's: must fail, not filter nonsense
        os.makedirs(other)
        for s, rows in enumerate(shards):
            write(os.path.join(other, f"{s:05d}.parquet"), rows[2:] + rows[:2])  # (row 0 is empty, row 1 is not)
        try:
            build("cqf_bad", parts(other), filter="my_filters:cqf_hash_k25")
        except RuntimeError as e:
            print(f"misaligned documents are refused: {e}")
        else:
            raise AssertionError("a misaligned mask was not detected")
        print(f"self-test passed: the pipeline kept exactly the top 25% ({len(expected)} of {len(ranked)}), same fingerprint twice; "
              f"corr(score, true quality) = {corr:.2f}")
    finally:
        shutil.rmtree(tmp)


def main():
    p = argparse.ArgumentParser(description="Classifier-based quality filtering of FineWeb (docs/cqf_experiment.md)")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test")
    a = sub.add_parser("check-flops")
    a.add_argument("--tiers", nargs="+", default=list(TIERS), choices=list(TIERS))
    a = sub.add_parser("analyze")
    a.add_argument("--tiers", nargs="+", default=list(TIERS), choices=list(TIERS))
    a.add_argument("--pool-docs", type=int, default=200_000)
    a.add_argument("--n-grid", nargs="+", type=int, default=[1000, 3000, 10_000, 30_000])
    a = sub.add_parser("score")
    a.add_argument("--tier", required=True, choices=list(TIERS))
    a.add_argument("--workers", type=int, default=None, help="processes of the 'hash' tier (default: all cores)")
    a.add_argument("--force", action="store_true")
    sub.add_parser("config")
    sub.add_parser("report")
    args = p.parse_args()
    if args.command == "self-test":
        self_test()
    elif args.command == "check-flops":
        check_flops(args.tiers)
    elif args.command == "analyze":
        analyze(args.tiers, args.pool_docs, args.n_grid)
    elif args.command == "score":
        score(args.tier, workers=args.workers, force=args.force)
    elif args.command == "config":
        write_configs()
    else:
        report_runs()


if __name__ == "__main__":
    main()
