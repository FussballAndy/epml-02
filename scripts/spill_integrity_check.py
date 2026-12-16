"""
Integrity check of built PRETRAINING sources against the _Spill.clear() stale-read bug (forum report).

Mechanism (nanochat/datapipe.py, read-only for us): build_source reuses one spill file per source. After each raw
part it reads the part's kept documents back in shuffled order, then clear() truncates the file and the next part is
written from offset 0 again -- but the reader handle opened in _Spill.get() stays open. CPython's BufferedReader
serves a seek that falls inside its cached window without touching the file, so reads of the new part that land in
the window cached at the end of the previous part return OLD bytes. The window is st_blksize bytes (256 KiB on the
GPFS home where our spills lived, 4 KiB on typical local disks -- hence "depends on the file system").
A stale read yields either fragments of old documents (a text that exists nowhere in the raw data) or, if offsets
happen to line up, an exact old document (a duplicate) -- and the real document of the new part is lost.

Check, per built source: the pipeline's own digest (SHA-1 of the whitespace-normalized text) of every train/val
document must (1) occur in the raw shards the source was built from, and (2) occur only once (the pipeline exact-dedups
before spilling). Counts are compared with the manifest. Digests are kept as 8-byte prefixes in sorted numpy arrays.

Usage: python scripts/spill_integrity_check.py [--sources a,b,...] [--output results/spill_integrity.json]
"""
import argparse
import hashlib
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nanochat.common import get_base_dir  # noqa: E402
from nanochat.datapipe import doc_text, read_manifest, source_root  # noqa: E402
from prepare_data import SOURCES  # noqa: E402  (registry: repo/config/split/columns/fmt, same as the build)

ALL = ["codeparrot", "codeparrot_dedup", "finemath", "fineweb", "fineweb_6", "fineweb_cqf_hash_k25",
       "fineweb_cqf_minilm256_k10", "fineweb_cqf_minilm256_k25", "fineweb_cqf_minilm256_k50"]


def digest(text):
    return int.from_bytes(hashlib.sha1(" ".join(text.split()).encode("utf-8")).digest()[:8], "little")


def raw_shard_digests(args):
    registry, path = args
    reg = SOURCES[registry]
    out = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=reg["columns"]):
        for record in batch.to_pylist():
            doc = reg["fmt"](record)
            if doc is None or not doc_text(doc).strip():
                continue
            out.append(digest(doc_text(doc)))
    return np.array(out, dtype=np.uint64)


def built_file_digests(path):
    out = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=["text"]):
        for t in batch.column(0).to_pylist():
            out.append(digest(t))
    return path, np.array(out, dtype=np.uint64)


def raw_paths(registry, num_shards):
    reg = SOURCES[registry]
    raw_dir = os.path.join(get_base_dir(), "raw", reg["repo"].replace("/", "--"), reg["config"], reg["split"])
    return [os.path.join(raw_dir, f"{i:05d}.parquet") for i in range(num_shards)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default=",".join(ALL))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--output", default="results/spill_integrity.json")
    args = ap.parse_args()

    raw_cache = {}  # (registry, shard path) -> digests
    results = {}
    with Pool(args.workers) as pool:
        for name in args.sources.split(","):
            m = read_manifest(name, "pretrain")
            spec = m["spec"]
            paths = raw_paths(spec["registry"], int(spec["num_shards"]))
            todo = [p for p in paths if (spec["registry"], p) not in raw_cache]
            for p, d in zip(todo, pool.map(raw_shard_digests, [(spec["registry"], p) for p in todo])):
                raw_cache[(spec["registry"], p)] = d
            raw = np.unique(np.concatenate([raw_cache[(spec["registry"], p)] for p in paths]))

            out_dir = source_root(name, "pretrain")
            files = [os.path.join(out_dir, o["file"]) for o in m["outputs"]]
            built = dict(pool.map(built_file_digests, files))
            allb = np.concatenate([built[f] for f in files])
            n_train = sum(len(built[f]) for f in files if "/train/" in f)
            n_val = sum(len(built[f]) for f in files if "/val/" in f)

            idx = np.searchsorted(raw, allb).clip(max=len(raw) - 1)
            missing = int((raw[idx] != allb).sum())
            uniq, cnt = np.unique(allb, return_counts=True)
            dup_docs = int((cnt[cnt > 1] - 1).sum())

            # locate offending documents (file, row, first chars) for the report
            examples = []
            if missing or dup_docs:
                dupset = set(uniq[cnt > 1].tolist())
                for f in files:
                    d = built[f]
                    i2 = np.searchsorted(raw, d).clip(max=len(raw) - 1)
                    bad = np.nonzero((raw[i2] != d) | np.isin(d, list(dupset)))[0][:20]
                    if len(bad):
                        texts = pq.read_table(f, columns=["text"]).column(0)
                        for b in bad:
                            examples.append({"file": os.path.relpath(f, out_dir), "row": int(b),
                                             "not_in_raw": bool(raw[i2[b]] != d[b]), "head": texts[int(b)].as_py()[:200]})
            r = {"train": n_train, "val": n_val, "manifest_train": m["counts"]["train"], "manifest_val": m["counts"]["val"],
                 "not_in_raw": missing, "duplicates": dup_docs, "raw_unique_docs": int(len(raw)), "examples": examples[:20]}
            r["ok"] = (missing == 0 and dup_docs == 0 and n_train == r["manifest_train"] and n_val == r["manifest_val"])
            results[name] = r
            print(name, {k: v for k, v in r.items() if k != "examples"}, flush=True)
            for e in examples[:5]:
                print("   ", e, flush=True)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=1)
    print("ALL OK" if all(r["ok"] for r in results.values()) else "PROBLEMS FOUND", "->", args.output)


if __name__ == "__main__":
    main()
