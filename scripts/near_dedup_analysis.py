"""
Near-duplicate ANALYSIS of built pretraining sources with MinHash + LSH (no training, no budget, no model).
Measures how many documents a FineWeb-style near-dedup would remove, per source and across sources.
Decisions and parameters: docs/near_dedup_analysis.md.

    python -m scripts.near_dedup_analysis --self-test                     # check the detector on synthetic pairs
    python -m scripts.near_dedup_analysis fineweb_6 finemath codeparrot   # full analysis -> results/near_dedup.json

Method (FineWeb's own MinHash parameters, so that our rates are comparable with theirs):
  text -> lowercase words (\\w+) -> set of word 5-gram shingles -> 112 MinHash values (datasketch.MinHash)
  -> LSH with 14 bands x 8 rows: two documents are candidates if all 8 values of any band agree (detection
  probability 1-(1-s^8)^14: 50% at Jaccard s = 0.69, 77% at 0.75, 92% at 0.80). The banding is done with numpy (same candidates as
  datasketch.MinHashLSH, checked by --self-test) because MinHashLSH keeps ~14 Python dict entries per document
  (~20 GB for our 8M documents) -> clusters = connected components of the candidate graph (scipy). Keeping one document per cluster, the others are "removable".
  Reported twice: as FineWeb does (every LSH candidate pair counts) and "verified" (only pairs whose
  MinHash-estimated Jaccard similarity is >= --threshold, which removes LSH false positives).
"""
import os
import re
import glob
import json
import time
import argparse
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
from datasketch import MinHash, LeanMinHash, MinHashLSH
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

NUM_PERM, BANDS, ROWS, NGRAM, SEED = 112, 14, 8, 5, 1  # FineWeb: 5-grams, 112 hashes = 14 buckets x 8
WORD_RE = re.compile(r"\w+")


def shingles(text):
    """Set of word 5-grams of a lowercased document (a document of < 5 words is one shingle)."""
    words = WORD_RE.findall(text.lower())
    if len(words) < NGRAM:
        return {" ".join(words).encode()}
    return {" ".join(words[i:i + NGRAM]).encode() for i in range(len(words) - NGRAM + 1)}


def signature(text):
    m = MinHash(num_perm=NUM_PERM, seed=SEED)
    m.update_batch(list(shingles(text)))
    return m.hashvalues.astype(np.uint32)  # datasketch's values are 32-bit (stored as uint64)


def process_file(job):
    """One parquet file -> (job, signatures [n, 112] uint32, characters per document [n])."""
    src_id, file_id, path, max_docs = job
    sigs, nchars = [], []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=["text"]):
        for t in batch.column(0).to_pylist():
            sigs.append(signature(t)); nchars.append(len(t))
            if max_docs and len(sigs) >= max_docs:
                break
        if max_docs and len(sigs) >= max_docs:
            break
    return job, np.stack(sigs), np.array(nchars, dtype=np.int64)


SCHEME = MinHash(num_perm=NUM_PERM, seed=SEED).scheme  # datasketch's hashing scheme ("affine32" in 2.0)


def lean(sig):
    return LeanMinHash(seed=SEED, hashvalues=sig.astype(np.uint64), scheme=SCHEME)


def candidate_pairs_datasketch(sig):
    """Reference implementation with datasketch.MinHashLSH (all pairs of a bucket; memory-heavy). Used by the
    self-test to check that candidate_pairs finds the same clusters."""
    lsh = MinHashLSH(num_perm=NUM_PERM, params=(BANDS, ROWS))
    us, vs = [], []
    for i in range(len(sig)):
        m = lean(sig[i])
        for j in lsh.query(m):
            us.append(j); vs.append(i)
        lsh.insert(i, m, check_duplication=False)
    return np.array(us, dtype=np.int64), np.array(vs, dtype=np.int64)


def candidate_pairs(sig):
    """LSH banding with numpy, the same candidates as MinHashLSH(params=(14, 8)): documents whose 8 values agree in
    some band share a bucket. Every member of a bucket is linked to the bucket's first document (a star), which gives
    the same connected components as all pairs, without quadratic blow-up for clusters of thousands of copies.
    Each band is keyed by a 64-bit mix of its 8 values (collisions: ~n^2/2^64, negligible; the verified mode
    compares the signatures themselves)."""
    us, vs = [], []
    mul = np.uint64(0x9E3779B97F4A7C15)
    for b in range(BANDS):
        key = np.zeros(len(sig), dtype=np.uint64)
        for j in range(b * ROWS, (b + 1) * ROWS):
            key = (key ^ sig[:, j].astype(np.uint64)) * mul
            key ^= key >> np.uint64(31)
        order = np.argsort(key, kind="stable")
        k = key[order]
        start = np.r_[True, k[1:] != k[:-1]]  # first document of every bucket
        head = order[np.maximum.accumulate(np.where(start, np.arange(len(k)), 0))]
        us.append(head[~start]); vs.append(order[~start])
    pairs = np.unique(np.stack([np.concatenate(us), np.concatenate(vs)], axis=1), axis=0)
    return pairs[:, 0], pairs[:, 1]


def components(n, u, v):
    g = coo_matrix((np.ones(len(u), dtype=np.int8), (u, v)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def removal_stats(label, nchars, mask):
    """Keep the first document of every cluster (inside `mask`); the others are removable."""
    idx = np.nonzero(mask)[0]
    _, first, inv, counts = np.unique(label[idx], return_index=True, return_inverse=True, return_counts=True)
    keep = np.zeros(len(idx), bool); keep[first] = True
    return {"docs": int(len(idx)),
            "docs_in_dup_clusters": int((counts[inv] > 1).sum()),
            "removable_docs": int((~keep).sum()),
            "removable_docs_frac": float((~keep).mean()) if len(idx) else 0.0,
            "removable_chars_frac": float(nchars[idx][~keep].sum() / max(1, nchars[idx].sum())),
            "dup_clusters": int((counts > 1).sum()),
            "cluster_sizes": {"2": int((counts == 2).sum()), "3-10": int(((counts >= 3) & (counts <= 10)).sum()),
                              "11-100": int(((counts >= 11) & (counts <= 100)).sum()), ">100": int((counts > 100).sum())}}


def read_doc(path, row):
    pf = pq.ParquetFile(path)
    for rg in range(pf.metadata.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        if row < n:
            return pf.read_row_group(rg, columns=["text"]).column(0)[row].as_py()
        row -= n


def self_test(n_docs=300):
    """Synthetic check: near-copies (a fraction of words replaced) must be found, unrelated documents not."""
    rng = np.random.default_rng(0)
    vocab = [f"w{i}" for i in range(5000)]
    base = [" ".join(rng.choice(vocab, 400)) for _ in range(n_docs)]
    print(f"{'words changed':>14} {'true Jaccard':>13} {'est. Jaccard':>13} {'LSH detection':>14}")
    for frac in [0.0, 0.01, 0.03, 0.05, 0.1, 0.2]:
        hits, jt, je = 0, [], []
        for t in base:
            w = t.split()
            for i in rng.choice(len(w), int(frac * len(w)), replace=False):
                w[i] = rng.choice(vocab)
            s1, s2 = shingles(t), shingles(" ".join(w))
            jt.append(len(s1 & s2) / len(s1 | s2))
            a, b = signature(t), signature(" ".join(w))
            je.append((a == b).mean())
            hits += any((a[k * ROWS:(k + 1) * ROWS] == b[k * ROWS:(k + 1) * ROWS]).all() for k in range(BANDS))
        print(f"{frac:>14.0%} {np.mean(jt):>13.3f} {np.mean(je):>13.3f} {hits / n_docs:>14.1%}")
    u, _ = candidate_pairs(np.stack([signature(t) for t in base]))
    print(f"unrelated documents: {len(u)} candidate pairs among {n_docs} (expected 0)")
    # the numpy banding must give the same clusters as datasketch.MinHashLSH: documents in groups of near-copies
    docs = []
    for g in range(100):
        w = base[g].split()
        for c in range(int(rng.integers(1, 5))):
            w2 = list(w)
            for i in rng.choice(len(w2), int(rng.choice([0.0, 0.01, 0.03, 0.05]) * len(w2)), replace=False):
                w2[i] = rng.choice(vocab)
            docs.append(" ".join(w2))
    sig = np.stack([signature(t) for t in docs])
    a = components(len(sig), *candidate_pairs(sig)); b = components(len(sig), *candidate_pairs_datasketch(sig))
    same = all(len(set(b[a == l])) == 1 for l in np.unique(a)) and len(np.unique(a)) == len(np.unique(b))
    print(f"numpy banding vs datasketch.MinHashLSH on {len(docs)} documents: "
          f"{len(np.unique(a))} vs {len(np.unique(b))} clusters, identical partition: {same}")
    assert same


def main():
    p = argparse.ArgumentParser(description="MinHash near-duplicate analysis of built pretraining sources")
    p.add_argument("sources", nargs="*", help="built pretraining sources")
    p.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    p.add_argument("--threshold", type=float, default=0.75, help="MinHash-estimated Jaccard of 'verified' pairs")
    p.add_argument("--max-docs-per-file", type=int, default=0, help="quick tests only (0 = all documents)")
    p.add_argument("--examples", type=int, default=5, help="largest clusters to show per source")
    p.add_argument("--output", default="results/near_dedup.json")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        return self_test()

    from nanochat.common import get_base_dir
    data = os.path.join(get_base_dir(), "data")
    files = [sorted(glob.glob(os.path.join(data, s, "train", "*.parquet"))) for s in args.sources]
    for s, f in zip(args.sources, files):
        assert f, f"source {s} is not built (no {data}/{s}/train/*.parquet)"
    jobs = [(si, fi, path, args.max_docs_per_file) for si, fs in enumerate(files) for fi, path in enumerate(fs)]
    print(f"{len(jobs)} files of {args.sources}, {args.workers} workers", flush=True)

    # 1. MinHash signatures (parallel over files)
    t0, out = time.time(), {}
    with Pool(args.workers) as pool:
        for job, sig, nch in pool.imap_unordered(process_file, jobs):
            out[job[:2]] = (sig, nch)
            print(f"  {args.sources[job[0]]} file {job[1]}: {len(sig):,} docs ({time.time() - t0:.0f}s)", flush=True)
    keys = sorted(out)
    sig = np.concatenate([out[k][0] for k in keys])
    nchars = np.concatenate([out[k][1] for k in keys])
    src = np.concatenate([np.full(len(out[k][0]), k[0]) for k in keys])
    loc = [(k, r) for k in keys for r in range(len(out[k][0]))]  # (source, file), row of every document
    del out
    print(f"signatures of {len(sig):,} documents: {time.time() - t0:.0f}s", flush=True)

    # 2. LSH candidate pairs over all sources together (so that cross-source duplicates are found too)
    u, v = candidate_pairs(sig)
    sim = (sig[u] == sig[v]).mean(axis=1)
    ver = sim >= args.threshold
    print(f"LSH candidate pairs: {len(u):,}, {ver.sum():,} with estimated Jaccard >= {args.threshold} "
          f"({time.time() - t0:.0f}s)", flush=True)

    # 3. clusters and removal statistics
    report = {"params": {"num_perm": NUM_PERM, "bands": BANDS, "rows": ROWS, "ngram": NGRAM, "seed": SEED,
                         "threshold": args.threshold, "max_docs_per_file": args.max_docs_per_file},
              "candidate_pairs": int(len(u)), "verified_pairs": int(ver.sum()), "sources": {}, "mixture": {}}
    for mode, sel in [("lsh", np.ones(len(u), bool)), ("verified", ver)]:
        uu, vv = u[sel], v[sel]
        same = src[uu] == src[vv]
        within = components(len(sig), uu[same], vv[same])  # duplicates inside each source
        across = components(len(sig), uu, vv)               # duplicates in the whole mixture
        for si, s in enumerate(args.sources):
            report["sources"].setdefault(s, {})[mode] = removal_stats(within, nchars, src == si)
        spanning = {}
        for lab in np.unique(across[uu[~same]]):
            names = "+".join(args.sources[i] for i in np.unique(src[across == lab]))
            spanning[names] = spanning.get(names, 0) + 1
        report["mixture"][mode] = {**removal_stats(across, nchars, np.ones(len(sig), bool)),
                                   "cross_source_pairs": int((~same).sum()), "clusters_spanning_sources": spanning}
        if mode == "verified":  # examples: the largest clusters of every source
            for si, s in enumerate(args.sources):
                idx = np.nonzero(src == si)[0]
                labs, counts = np.unique(within[idx], return_counts=True)
                ex = []
                for lab, c in sorted(zip(labs, counts), key=lambda x: -x[1])[:args.examples]:
                    if c < 2:
                        break
                    members = idx[within[idx] == lab]
                    (s0, f0), r0 = loc[members[0]]; (s1, f1), r1 = loc[members[1]]
                    ex.append({"size": int(c),
                               "est_jaccard_to_first": float((sig[members[1:]] == sig[members[0]]).mean()),
                               "first": " ".join(read_doc(files[s0][f0], r0).split())[:300],
                               "second": " ".join(read_doc(files[s1][f1], r1).split())[:300]})
                report["sources"][s]["largest_clusters"] = ex

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=1)
    print(f"\n{'source':<12} {'docs':>10} | {'removable (LSH)':>22} | {'removable (verified)':>22}")
    print(f"{'':<12} {'':>10} | {'docs':>8} {'%docs':>6} {'%chars':>6} | {'docs':>8} {'%docs':>6} {'%chars':>6}")
    for s, r in list(report["sources"].items()) + [("MIXTURE", report["mixture"])]:
        a, b = r["lsh"], r["verified"]
        print(f"{s:<12} {a['docs']:>10,} | {a['removable_docs']:>8,} {a['removable_docs_frac']:>6.2%} "
              f"{a['removable_chars_frac']:>6.2%} | {b['removable_docs']:>8,} {b['removable_docs_frac']:>6.2%} "
              f"{b['removable_chars_frac']:>6.2%}")
    print(f"clusters spanning sources (verified): {report['mixture']['verified']['clusters_spanning_sources']}")
    print(f"written to {args.output} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
