"""
Error analysis of the code family: classify WHY each program of a saved evaluation (scripts/evaluate.py --save-outputs)
fails, so that "mbpp_easy is 4%" becomes "x% are syntax errors, y% use the wrong function name, ...".

Each failing program is re-executed (same sandbox as the official scorer, tasks/eval_suite.py) and put in the FIRST
matching category:
    empty          no code extracted
    truncated      generation hit the 512-token cap (the program is cut off)
    syntax         the program does not compile
    wrong_name     the required entry point (mbpp: `find_Divisor`, python_math: `solution`) is never defined
    runtime        an exception other than AssertionError (NameError, TypeError, IndexError, ...)
    timeout        killed after the timeout (e.g. infinite loop, input())
    wrong_answer   runs, but an assert fails
Also reported: passes the visible test but not the hidden ones (over-fitting the shown example), programs that call
input()/print only, and the mean program length.

    python -m scripts.code_error_analysis --outputs results/outputs_sft.jsonl results/outputs_rl.jsonl \
        --names sft rl --output results/code_error_analysis.json
"""

import argparse
import ast
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from nanochat.execution import execute_code
from tasks.eval_suite import load_suite, build_program
from tasks.eval_suite import CODE_TIMEOUT_SECONDS, CODE_MEMORY_BYTES

MAX_NEW_TOKENS = 512
CATEGORIES = ["correct", "empty", "truncated", "syntax", "wrong_name", "runtime", "timeout", "wrong_answer"]


def entry_point(item):
    return item.get("entry_point") or "solution"


def defines(code, name):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return bool(re.search(rf"def\s+{re.escape(name)}\s*\(", code))
    return any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == name
               for n in ast.walk(tree)) or any(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store)
                                               for n in ast.walk(tree))


def run(item, code, tests):
    return execute_code(build_program(item, code, tests), timeout=CODE_TIMEOUT_SECONDS,
                        maximum_memory_bytes=CODE_MEMORY_BYTES)


def classify(item, record, prompt_tokens):
    code = record["extracted"] or ""
    if record["correct"]:
        return "correct", None
    if not code.strip():
        return "empty", None
    if prompt_tokens is not None and record["tokens"] - prompt_tokens >= MAX_NEW_TOKENS:
        return "truncated", None
    try:
        compile(code, "<program>", "exec")
    except SyntaxError as e:
        return "syntax", f"{type(e).__name__}: {e.msg}"
    if not defines(code, entry_point(item)):
        return "wrong_name", None
    result = run(item, code, item["test"])
    if result.timeout:
        return "timeout", None
    if result.success: # can only happen if the record was over the inference allowance
        return "correct", None
    error = result.error or ""
    if error.startswith("AssertionError") or error == "AssertionError":
        return "wrong_answer", None
    return "runtime", error.split(":")[0]


def analyse(records, items, tokenizer):
    out = {}
    by_subset = {}
    for r in records:
        if r["family"] == "code":
            by_subset.setdefault(r["subset"], []).append(r)
    for subset, recs in sorted(by_subset.items()):
        def one(r):
            item = items[r["id"]]
            prompt = None
            if tokenizer is not None: # the prompt exactly as the solver renders it (MeteredLM.render_chat)
                prompt = len(tokenizer.render_for_completion({"messages": [{"role": "user", "content": item["question"]},
                                                                            {"role": "assistant", "content": ""}]}))
            cat, detail = classify(item, r, prompt)
            visible_only = False
            if cat == "wrong_answer" and item.get("visible_tests"):
                visible_only = bool(run(item, r["extracted"], "\n".join(item["visible_tests"])).success)
            code = r["extracted"] or ""
            return {"id": r["id"], "category": cat, "detail": detail, "visible_only": visible_only,
                    "uses_input": "input(" in code, "lines": code.count("\n") + 1 if code.strip() else 0,
                    "has_def": "def " in code, "has_class": "class " in code}
        with ThreadPoolExecutor(max_workers=8) as pool:
            rows = list(pool.map(one, recs))
        cats = Counter(x["category"] for x in rows)
        out[subset] = {
            "n": len(rows),
            "categories": {c: cats.get(c, 0) for c in CATEGORIES},
            "runtime_errors": dict(Counter(x["detail"] for x in rows if x["category"] == "runtime").most_common()),
            "syntax_errors": dict(Counter(x["detail"] for x in rows if x["category"] == "syntax").most_common(5)),
            "passes_visible_fails_hidden": sum(x["visible_only"] for x in rows),
            "uses_input": sum(x["uses_input"] for x in rows),
            "uses_class": sum(x["has_class"] for x in rows),
            "mean_lines": sum(x["lines"] for x in rows) / max(1, len(rows)),
            "per_item": rows,
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs", nargs="+", required=True, help="jsonl files written by evaluate.py --save-outputs")
    parser.add_argument("--names", nargs="+", default=None, help="a name per outputs file")
    parser.add_argument("--suite", default="data/val")
    parser.add_argument("--output", default="results/code_error_analysis.json")
    parser.add_argument("--examples", type=int, default=3, help="failing mbpp_easy programs to print per category")
    args = parser.parse_args()
    names = args.names or [os.path.basename(p) for p in args.outputs]
    items = {it["id"]: it for it in load_suite(args.suite, families=("code",))}
    try:
        from nanochat.tokenizer import get_tokenizer
        tokenizer = get_tokenizer()
    except Exception as e: # no tokenizer: truncation is not detected
        print(f"No tokenizer ({e}); the 'truncated' category is disabled")
        tokenizer = None

    report = {}
    for name, path in zip(names, args.outputs):
        with open(path) as f:
            records = [json.loads(l) for l in f if l.strip()]
        report[name] = analyse(records, items, tokenizer)
        for subset, s in report[name].items():
            print(f"\n== {name} | {subset} (n={s['n']}) ==")
            for c in CATEGORIES:
                print(f"  {c:13s} {s['categories'][c]:4d}  ({100 * s['categories'][c] / s['n']:.1f}%)")
            print(f"  runtime errors: {s['runtime_errors']}")
            print(f"  syntax errors: {s['syntax_errors']}")
            print(f"  passes visible test but not hidden: {s['passes_visible_fails_hidden']} | uses input(): "
                  f"{s['uses_input']} | defines a class: {s['uses_class']} | mean lines {s['mean_lines']:.1f}")
        recs = {r["id"]: r for r in records}
        shown = Counter()
        for x in report[name].get("mbpp_easy", {}).get("per_item", []):
            if x["category"] != "correct" and shown[x["category"]] < args.examples:
                shown[x["category"]] += 1
                item = items[x["id"]]
                print(f"\n--- {name} {x['id']} [{x['category']}{' ' + x['detail'] if x['detail'] else ''}] "
                      f"expects {item['entry_point']} | {item['prompt'][:100]}\n{(recs[x['id']]['extracted'] or '')[:600]}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=1)
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
