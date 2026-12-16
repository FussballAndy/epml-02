"""
What the pretraining loader actually trains on from each source (docs/mixture_study.md section 7.6).

Replays the packing of nanochat/dataloader.py (tokenizing_distributed_data_loader_bos_bestfit: rows of T + 1 = 1025
tokens, a buffer of 1,000 documents, best fit of whole documents, otherwise the shortest buffered document is cropped
to the remaining space and its tail is discarded; the next source is the one most behind its share of tokens READ)
on token lengths of real documents. Reports per source:
  - yield (trained / read tokens), to check the replay against the measured yields (CodeParrot 0.176, FineMath 0.446);
  - how documents are used: placed whole, or cropped to an opening of how many tokens;
  - for CodeParrot, what the trained openings contain compared with whole files: share of tokens in comment,
    docstring, import and blank lines, and licence headers.

    python -m scripts.packing_analysis --docs 20000 --output results/packing_analysis.json
"""
import argparse
import glob
import io
import json
import os
import random
import re
import tokenize as pytokenize

import numpy as np
import pyarrow.parquet as pq

from nanochat.common import get_base_dir
from nanochat.tokenizer import get_tokenizer

ROW = 1024 + 1
BUFFER = 1000


def sample_docs(source, n, seed=0):
    files = sorted(glob.glob(os.path.join(get_base_dir(), "data", source, "train", "*.parquet")))
    rng = random.Random(seed)
    groups = [(f, g) for f in files for g in range(pq.ParquetFile(f).metadata.num_row_groups)]
    rng.shuffle(groups)
    docs = []
    for f, g in groups:
        t = pq.ParquetFile(f).read_row_group(g)
        docs.extend(t.column(t.column_names[0]).to_pylist())
        if len(docs) >= n:
            break
    return docs[:n]


def replay(streams, weights, n_read=600_000, burn_in=60_000, seed=0):
    """streams: {source: list of token lengths (incl. BOS) of sampled documents}; weights: {source: share of tokens
    read}. The loader streams indefinitely, so documents are drawn with replacement from the sample until n_read
    documents have been read. Documents read during the first burn_in reads are not counted, nor are those still
    buffered at the end. This is the steady state, without the end effects of a finite stream. The buffer is kept
    sorted by length: best fit = the largest length <= the remaining space, crop = the shortest.
    Returns per source: read, trained, and per counted document (index into the sample, trained length)."""
    import bisect
    rng = random.Random(seed)
    read = {s: 0 for s in streams}
    trained = {s: 0 for s in streams}
    used = {s: [] for s in streams}
    total_read = {s: 0 for s in streams} # for the mixture balance (all reads, as the loader counts them)
    buf = [] # sorted (length, serial, source, index, counted)
    serial = 0

    def refill():
        nonlocal serial
        tot = sum(total_read.values())
        s = max(weights, key=lambda k: weights[k] * (tot + 1) - total_read[k])
        for _ in range(16): # the loader reads documents in batches
            j = rng.randrange(len(streams[s]))
            L = streams[s][j]
            counted = serial >= burn_in
            bisect.insort(buf, (L, serial, s, j, counted))
            total_read[s] += L
            if counted:
                read[s] += L
            serial += 1

    def take(i, t):
        L, _, s, j, counted = buf.pop(i)
        if counted:
            trained[s] += t
            used[s].append((j, t))

    while serial < n_read:
        p = 0
        while p < ROW:
            while len(buf) < BUFFER:
                refill()
            rem = ROW - p
            i = bisect.bisect_right(buf, (rem, float("inf"))) - 1
            if i >= 0: # the largest document that fits entirely
                L = buf[i][0]
                take(i, L)
                p += L
            else: # nothing fits: crop the shortest to the remaining space, discard its tail
                take(0, rem)
                p += rem
    for L, _, s, _, counted in buf: # still buffered at the end: never had their chance
        if counted:
            read[s] -= L
    return read, trained, used


def line_kinds(code):
    """Per line: 'comment', 'docstring', 'import', 'blank' or 'code' (Python tokenizer; falls back to regexes)."""
    lines = code.split("\n")
    kinds = ["code"] * len(lines)
    for i, l in enumerate(lines):
        s = l.strip()
        if not s:
            kinds[i] = "blank"
        elif s.startswith("#"):
            kinds[i] = "comment"
        elif re.match(r"(import|from)\s+\w", s):
            kinds[i] = "import"
    try: # docstrings: string tokens that form a whole statement
        prev = pytokenize.NEWLINE
        for tok in pytokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == pytokenize.STRING and prev in (pytokenize.NEWLINE, pytokenize.INDENT, pytokenize.DEDENT, pytokenize.NL):
                for r in range(tok.start[0] - 1, tok.end[0]):
                    if r < len(kinds):
                        kinds[r] = "docstring"
            if tok.type not in (pytokenize.COMMENT, pytokenize.NL):
                prev = tok.type
    except (pytokenize.TokenError, IndentationError, SyntaxError):
        pass
    return lines, kinds


def composition(tok, docs, cuts):
    """Token shares by line kind, for the trained prefixes (cuts[i] tokens of doc i) and for the whole files."""
    tot = {"prefix": {}, "whole": {}, "rest": {}}
    licence_prefix = licence_files = 0
    for d, cut in zip(docs, cuts):
        lines, kinds = line_kinds(d)
        lens = [len(x) for x in tok.encode([l + "\n" for l in lines])]
        acc = 1 # BOS
        for l, k in zip(lens, kinds):
            part = "prefix" if acc < cut else "rest"
            tot["whole"][k] = tot["whole"].get(k, 0) + l
            tot[part][k] = tot[part].get(k, 0) + l
            acc += l
        head = "\n".join(lines[:40]).lower()
        if re.search(r"licen[cs]e|copyright", head):
            licence_files += 1
    share = {p: {k: v / max(1, sum(c.values())) for k, v in sorted(c.items())} for p, c in tot.items()}
    return share, licence_files / len(docs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", type=int, default=20000, help="documents sampled per source")
    ap.add_argument("--output", default="results/packing_analysis.json")
    args = ap.parse_args()
    tok = get_tokenizer()
    bos = tok.get_bos_token_id()
    docs = {s: sample_docs(s, args.docs) for s in ["codeparrot", "finemath"]}
    lens = {s: [len(x) for x in tok.encode(d, prepend=bos)] for s, d in docs.items()}
    out = {"row": ROW, "buffer": BUFFER, "docs_per_source": args.docs}
    for s, L in lens.items():
        a = np.array(L)
        out[f"{s}_lengths"] = {"mean": float(a.mean()), "median": float(np.median(a)),
                               "share_docs_longer_than_row": float((a > ROW).mean()),
                               "share_tokens_in_docs_longer_than_row": float(a[a > ROW].sum() / a.sum())}
    for name, w in [("pure_codeparrot", {"codeparrot": 1.0}), ("pure_finemath", {"finemath": 1.0}),
                    ("M6", {"finemath": 0.5, "codeparrot": 0.5})]:
        read, trained, used = replay({s: lens[s] for s in w}, w)
        res = {}
        for s in w:
            u = used[s]
            whole = sum(1 for j, t in u if t == lens[s][j])
            cut = [t for j, t in u if t < lens[s][j]]
            res[s] = {"yield": trained[s] / read[s], "docs_used": len(u), "share_placed_whole": whole / len(u),
                      "share_cropped": len(cut) / len(u),
                      "cropped_opening_tokens": {"median": float(np.median(cut)) if cut else 0,
                                                 "p10": float(np.percentile(cut, 10)) if cut else 0,
                                                 "p90": float(np.percentile(cut, 90)) if cut else 0},
                      "share_of_trained_tokens_from_cropped_openings": sum(cut) / max(1, trained[s])}
            if s == "codeparrot" and name == "M6":
                cuts = {j: t for j, t in u}
                idx = [j for j, _ in u][:3000]
                share, lic = composition(tok, [docs[s][j] for j in idx], [cuts[j] for j in idx])
                res[s]["line_kinds_token_share"] = share
                res[s]["files_with_licence_or_copyright_in_first_40_lines"] = lic
        out[name] = res
        print(name, json.dumps(res, indent=1))
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k.endswith("_lengths")}, indent=1))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
