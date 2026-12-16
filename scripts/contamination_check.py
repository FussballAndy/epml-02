"""
Near-duplicate contamination check of our training data against the validation suite (data/val), complementing
the pipeline's exact 13-/8-gram decontamination (nanochat/datapipe.py). Design: docs/contamination_check.md.

Three checks:
  1. near-duplicate questions (SFT and RL sources): every user turn is compared with every val problem on word
     3-gram shingles (lowercased \\w+ tokens, numbers kept). Exact Jaccard similarity and containment
     (= share of the val problem's shingles found in the training text) are computed with an inverted index of the
     val shingles. The reference set is only 638 problems, so no MinHash approximation is needed.
  2. arithmetic expressions: the val subset math/arithmetic asks "What is A <op> B?" (5 words, below the pipeline's
     8-gram minimum). Every training text (all turns) is searched for the expression "A <op> B" in words or symbols
     (B <op> A too for + and x).
  3. (--pretrain) the same near-duplicate check on pretraining documents (FineMath, CodeParrot), by containment
     only, since a val problem inside a long web page has a tiny Jaccard similarity.

    python -m scripts.contamination_check [--pretrain finemath codeparrot] --output results/contamination_check.json
"""

import argparse
import glob
import json
import os
import re
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

from tasks.eval_suite import load_suite

NGRAM = 3
WORD = re.compile(r"\w+")
# instruction lines shared by many problems; they would inflate every similarity
BOILERPLATE = ["Write a Python function `solution()` that computes and returns the numerical answer to this problem."]
SFT_SOURCES = ["gsm8k", "mbpp", "smoltalk", "tinygsm_200k", "metamathqa", "magicoder"]
RL_SOURCES = ["gsm8k", "tinygsm", "mbpp"]
JACCARD_LEVELS = [0.5, 0.7, 0.9]
CONTAIN_LEVELS = [0.7, 0.9, 1.0]
OPS = {"times": "*", "*": "*", "x": "*", "×": "*", "multiplied by": "*", "plus": "+", "+": "+", "minus": "-", "-": "-",
       "divided by": "/", "/": "/", "÷": "/"}
EXPR = re.compile(r"(-?\d+)\s*(multiplied by|divided by|times|plus|minus|[*x×+\-/÷])\s*(-?\d+)")


def clean(text):
    for b in BOILERPLATE:
        text = text.replace(b, " ")
    return text


def shingles(text):
    words = WORD.findall(clean(text).lower())
    if len(words) < NGRAM:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + NGRAM]) for i in range(len(words) - NGRAM + 1)}


def text_of(content):
    return content if isinstance(content, str) else "".join(p.get("text", "") for p in content if isinstance(p, dict))


# -----------------------------------------------------------------------------
# reference: the validation suite

def load_reference(suite):
    items = load_suite(suite, families=("math", "code"))
    ref = []
    for it in items:
        text = it.get("prompt") or it["question"]
        ref.append({"id": it["id"], "subset": it["subset"], "text": text, "shingles": shingles(text)})
    index = defaultdict(list)
    for j, r in enumerate(ref):
        if r["subset"] == "arithmetic":
            continue # template questions: check 2 instead
        for s in r["shingles"]:
            index[s].append(j)
    exprs = {}
    for j, r in enumerate(ref):
        if r["subset"] == "arithmetic":
            m = EXPR.search(r["text"].replace("What is", ""))
            if m:
                exprs.setdefault(key(m), []).append(j)
    return ref, dict(index), exprs


def key(m):
    a, op, b = m.group(1), OPS[m.group(2)], m.group(3)
    if op in "+*" and int(a) > int(b):
        a, b = b, a
    return f"{a}{op}{b}"


_REF = _INDEX = _EXPRS = None


def _init(suite):
    global _REF, _INDEX, _EXPRS
    _REF, _INDEX, _EXPRS = load_reference(suite)


def match(text, jaccard=True):
    """Best matches of one training text: list of (val index, jaccard, containment) above the lowest levels."""
    sh = shingles(text)
    hits = Counter()
    for s in sh:
        for j in _INDEX.get(s, ()):
            hits[j] += 1
    out = []
    for j, inter in hits.items():
        n_ref = len(_REF[j]["shingles"])
        contain = inter / n_ref
        jac = inter / (len(sh) + n_ref - inter) if jaccard else 0.0
        if contain >= CONTAIN_LEVELS[0] or jac >= JACCARD_LEVELS[0]:
            out.append((j, jac, contain))
    return out


def expressions(text):
    return sorted({k for m in EXPR.finditer(text) if (k := key(m)) in _EXPRS})


def _work_texts(batch):
    """batch: list of (doc index, user text, full text) -> list of (doc index, matches, arithmetic keys)."""
    out = []
    for i, user, full in batch:
        m = match(user)
        e = expressions(full)
        if m or e:
            out.append((i, m, e, user[:300]))
    return out


def _work_parquet(args):
    path, rg = args
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    table = pf.read_row_group(rg)
    col = table.column(table.column_names[0]).to_pylist()
    out = []
    for i, text in enumerate(col):
        m = match(text, jaccard=False)
        if m:
            out.append((f"{os.path.basename(path)}:{rg}:{i}", m, [], text[:300]))
    return out, len(col)


# -----------------------------------------------------------------------------

def summarize(name, kind, n_docs, results, ref):
    """Per source: training docs and val problems above each level, and the closest examples."""
    best = {} # val index -> (jaccard, containment, doc, snippet)
    docs_j = {t: 0 for t in JACCARD_LEVELS}
    docs_c = {t: 0 for t in CONTAIN_LEVELS}
    arith_docs, arith_items = 0, set()
    for doc, matches, exprs, snippet in results:
        if matches:
            mj = max(m[1] for m in matches)
            mc = max(m[2] for m in matches)
            for t in JACCARD_LEVELS:
                docs_j[t] += mj >= t
            for t in CONTAIN_LEVELS:
                docs_c[t] += mc >= t
            for j, jac, con in matches:
                score = max(jac, con)
                if j not in best or score > max(best[j][0], best[j][1]):
                    best[j] = (jac, con, doc, snippet)
        if exprs:
            arith_docs += 1
            arith_items.update(j for k in exprs for j in _EXPRS[k])
    items_j = {t: sum(b[0] >= t for b in best.values()) for t in JACCARD_LEVELS}
    items_c = {t: sum(b[1] >= t for b in best.values()) for t in CONTAIN_LEVELS}
    by_subset = Counter(ref[j]["subset"] for j, b in best.items() if b[0] >= 0.7 or b[1] >= 0.9)
    examples = sorted(best.items(), key=lambda kv: -max(kv[1][0], kv[1][1]))[:15]
    return {
        "source": name, "kind": kind, "docs": n_docs,
        "docs_jaccard_ge": docs_j, "docs_containment_ge": docs_c,
        "val_items_jaccard_ge": items_j, "val_items_containment_ge": items_c,
        "val_items_flagged_by_subset (J>=0.7 or C>=0.9)": dict(by_subset),
        "arithmetic": {"docs_with_val_expression": arith_docs, "val_items_found": len(arith_items)},
        "examples": [{"val_id": ref[j]["id"], "val_text": ref[j]["text"][:300], "jaccard": round(b[0], 3),
                      "containment": round(b[1], 3), "train_doc": str(b[2]), "train_text": b[3]} for j, b in examples],
    }


def print_summary(s):
    print(f"\n== {s['kind']} {s['source']}: {s['docs']:,} docs")
    print(f"  training docs  Jaccard >= {JACCARD_LEVELS}: {list(s['docs_jaccard_ge'].values())} | "
          f"containment >= {CONTAIN_LEVELS}: {list(s['docs_containment_ge'].values())}")
    print(f"  val problems   Jaccard >= {JACCARD_LEVELS}: {list(s['val_items_jaccard_ge'].values())} | "
          f"containment >= {CONTAIN_LEVELS}: {list(s['val_items_containment_ge'].values())}")
    print(f"  flagged val problems by subset: {s['val_items_flagged_by_subset (J>=0.7 or C>=0.9)']}")
    print(f"  arithmetic: {s['arithmetic']}")
    for e in s["examples"][:5]:
        print(f"   J={e['jaccard']:.2f} C={e['containment']:.2f} {e['val_id']}: {e['val_text'][:110]!r}\n"
              f"      train {e['train_doc']}: {e['train_text'][:160]!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", default="data/val")
    parser.add_argument("--sft", nargs="*", default=SFT_SOURCES)
    parser.add_argument("--rl", nargs="*", default=RL_SOURCES)
    parser.add_argument("--pretrain", nargs="*", default=[], help="pretraining sources (containment only; slow)")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--output", default="results/contamination_check.json")
    args = parser.parse_args()

    from tasks.registry import build_task
    from nanochat.common import get_base_dir
    _init(args.suite)
    ref = _REF
    print(f"reference: {len(ref)} val problems, {len(_INDEX):,} distinct shingles (non-arithmetic), "
          f"{len(_EXPRS)} arithmetic expressions")
    report = {"ngram": NGRAM, "jaccard_levels": JACCARD_LEVELS, "containment_levels": CONTAIN_LEVELS, "sources": []}

    def save():
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(report, f, indent=1)

    with Pool(args.workers, initializer=_init, initargs=(args.suite,)) as pool:
        for kind, names in (("sft", args.sft), ("rl", args.rl)):
            for name in names:
                t0 = time.time()
                task, _ = build_task(name, kind)
                docs = []
                for i in range(len(task)):
                    msgs = task[i]["messages"]
                    user = "\n".join(text_of(m["content"]) for m in msgs if m["role"] == "user")
                    full = "\n".join(text_of(m["content"]) for m in msgs)
                    docs.append((i, user, full))
                batches = [docs[k:k + 2000] for k in range(0, len(docs), 2000)]
                results = [r for out in pool.imap(_work_texts, batches) for r in out]
                s = summarize(name, kind, len(docs), results, ref)
                report["sources"].append(s)
                print_summary(s)
                print(f"  ({time.time() - t0:.0f}s)", flush=True)
                save()
        for name in args.pretrain:
            t0 = time.time()
            import pyarrow.parquet as pq
            files = sorted(glob.glob(os.path.join(get_base_dir(), "data", name, "train", "*.parquet")))
            tasks = [(f, rg) for f in files for rg in range(pq.ParquetFile(f).metadata.num_row_groups)]
            results, n = [], 0
            for out, count in pool.imap_unordered(_work_parquet, tasks):
                results.extend(out)
                n += count
            s = summarize(name, "pretrain", n, results, ref)
            report["sources"].append(s)
            print_summary(s)
            print(f"  ({time.time() - t0:.0f}s)", flush=True)
            save()
    save()
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
