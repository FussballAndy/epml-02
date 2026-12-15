"""
Fit a mixture model to the results of the pretraining mixture study (docs/mixture_study.md) and choose the mixture
for the d12 transfer run. Runs automatically after all study runs (runs/mixture_study.sh).

    python -m scripts.mixture_fit --study configs/mixture_study.json --bpb results/mixture_study_bpb.json

Model (Scheffe mixture polynomials, the standard models for mixture experiments; proportions x1+x2+x3 = 1):
  linear     y = b1 x1 + b2 x2 + b3 x3                                    (3 parameters)
  quadratic  y = linear + b12 x1 x2 + b13 x1 x3 + b23 x2 x3                (6 parameters)
Selection rule (fixed before the results, docs/mixture_study.md D6):
  1. For the target (the validation score after SFT), compute the leave-one-out RMSE of: the mean only, the
     linear and the quadratic model.
  2. If the best of the two mixture models has a lower LOO RMSE than the mean, the chosen mixture is the argmax of
     that model over the simplex (5% grid). Otherwise the fit carries no information and the chosen mixture is the
     best OBSERVED point.
Writes results/mixture_fit.json, results/mixture_fit.md and configs/mixtures/mixture_best.json (read by the
transfer run at its start).
"""
import os
import json
import argparse
import itertools
import numpy as np

parser = argparse.ArgumentParser(description="fit the mixture study and choose the transfer mixture")
parser.add_argument("--study", default="configs/mixture_study.json")
parser.add_argument("--bpb", default="results/mixture_study_bpb.json")
parser.add_argument("--target", default="score", help="score | math | code")
parser.add_argument("--grid-step", type=float, default=0.05)
parser.add_argument("--out-mixture", default="configs/mixtures/mixture_best.json")
args = parser.parse_args()

study = json.load(open(args.study))
sources, prefix = study["sources"], study["tag_prefix"]


def features(x, model):
    x = np.atleast_2d(x)
    cols = [x[:, 0], x[:, 1], x[:, 2]]
    if model == "quadratic":
        cols += [x[:, i] * x[:, j] for i, j in [(0, 1), (0, 2), (1, 2)]]
    return np.stack(cols, axis=1)


def fit(X, y, model):
    return np.linalg.lstsq(features(X, model), y, rcond=None)[0]


def predict(beta, X, model):
    return features(X, model) @ beta


def loo_rmse(X, y, model):
    errs = []
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        if model == "mean":
            pred = y[m].mean()
        else:
            if m.sum() < features(X[:1], model).shape[1]:
                return float("inf")  # not enough points left to fit
            pred = predict(fit(X[m], y[m], model), X[i:i + 1], model)[0]
        errs.append(pred - y[i])
    return float(np.sqrt(np.mean(np.square(errs))))


# ---- collect the results of every point
bpb = json.load(open(args.bpb))["bpb"] if os.path.exists(args.bpb) else {}
rows = []
for name, w in study["points"].items():
    tag = prefix + name
    path = f"results/{tag}_sft.json"
    if not os.path.exists(path):
        print(f"{name}: no result ({path}), left out")
        continue
    r = json.load(open(path))["summary"]
    row = {"point": name, "x": [float(v) for v in w], "score": 100 * r["final_score"],
           "math": 100 * r["families"]["math"], "code": 100 * r["families"]["code"],
           "subsets": {k: 100 * v["accuracy"] for k, v in r["subsets"].items()},
           "bpb": bpb.get(f"base:{tag}", {})}
    rows.append(row)
assert len(rows) >= 4, f"only {len(rows)} points have results: too few to fit"
X = np.array([r["x"] for r in rows]); X = X / X.sum(axis=1, keepdims=True)
report = {"target": args.target, "points": rows, "models": {}}

# ---- fit every metric (the target decides; the others are reported)
metrics = ["score", "math", "code"] + [f"bpb_{s}" for s in sources]
grid = np.array([(a, b, round(1 - a - b, 6)) for a, b in itertools.product(np.arange(0, 1 + 1e-9, args.grid_step), repeat=2)
                 if a + b <= 1 + 1e-9])
for metric in metrics:
    if metric.startswith("bpb_"):
        if not all(metric[4:] in r["bpb"] for r in rows):
            continue
        y = np.array([r["bpb"][metric[4:]] for r in rows])
    else:
        y = np.array([r[metric] for r in rows])
    res = {"loo_rmse": {m: loo_rmse(X, y, m) for m in ["mean", "linear", "quadratic"]}}
    best_model = min(["linear", "quadratic"], key=lambda m: res["loo_rmse"][m])
    res["best_model"] = best_model
    res["informative"] = res["loo_rmse"][best_model] < res["loo_rmse"]["mean"]
    beta = fit(X, y, best_model)
    res["coefficients"] = dict(zip(["x_" + s for s in sources] + ([f"x_{a}*x_{b}" for a, b in itertools.combinations(sources, 2)]
                                   if best_model == "quadratic" else []), map(float, beta)))
    pred = predict(beta, grid, best_model)
    k = np.argmin(pred) if metric.startswith("bpb_") else np.argmax(pred)  # bpb: lower is better
    res["optimum"] = {"x": dict(zip(sources, map(float, grid[k]))), "predicted": float(pred[k])}
    report["models"][metric] = res

# ---- choose the transfer mixture by the pre-registered rule
t = report["models"][args.target]
best_obs = max(rows, key=lambda r: r[args.target])
if t["informative"]:
    chosen = t["optimum"]["x"]
    reason = (f"{t['best_model']} model of {args.target} is informative (LOO RMSE {t['loo_rmse'][t['best_model']]:.2f} < "
              f"mean-only {t['loo_rmse']['mean']:.2f}): its optimum, predicted {t['optimum']['predicted']:.1f}")
else:
    chosen = dict(zip(sources, best_obs["x"]))
    reason = (f"no mixture model beats the mean in LOO RMSE (mean-only {t['loo_rmse']['mean']:.2f}): best observed point "
              f"{best_obs['point']} ({best_obs[args.target]:.1f})")
report["chosen"] = {"mixture": chosen, "reason": reason, "best_observed": best_obs["point"]}
anchor = dict(zip(sources, study["points"]["A"]))
report["chosen"]["same_as_anchor"] = all(abs(chosen[s] - anchor[s]) < 0.026 for s in sources)

os.makedirs("results", exist_ok=True)
json.dump(report, open("results/mixture_fit.json", "w"), indent=1)
json.dump({"comment": f"Chosen by scripts/mixture_fit.py ({reason}). Read by runs/mixture_transfer.slurm.",
           "sources": {s: round(v, 4) for s, v in chosen.items() if v > 0}}, open(args.out_mixture, "w"), indent=1)

# ---- human-readable summary
lines = ["| Point | " + " | ".join(sources) + " | Score | Math | Code | " + " | ".join(f"bpb {s}" for s in sources) + " |",
         "|" + "---|" * (4 + 2 * len(sources))]
for r in sorted(rows, key=lambda r: -r["score"]):
    lines.append(f"| {r['point']} | " + " | ".join(f"{v:.0%}" for v in r["x"]) +
                 f" | {r['score']:.1f} | {r['math']:.1f} | {r['code']:.1f} | " +
                 " | ".join(f"{r['bpb'].get(s, float('nan')):.4f}" for s in sources) + " |")
lines += ["", "| Metric | LOO RMSE mean / linear / quadratic | Model | Informative | Optimum | Predicted |", "|---|---|---|---|---|---|"]
for m, res in report["models"].items():
    l = res["loo_rmse"]
    lines.append(f"| {m} | {l['mean']:.4g} / {l['linear']:.4g} / {l['quadratic']:.4g} | {res['best_model']} | "
                 f"{res['informative']} | " + ", ".join(f"{s} {v:.0%}" for s, v in res["optimum"]["x"].items()) +
                 f" | {res['optimum']['predicted']:.4g} |")
lines += ["", f"**Chosen mixture for the d12 transfer run:** " + ", ".join(f"{s} {v:.0%}" for s, v in chosen.items()),
          f"({reason}). Same as the anchor A: {report['chosen']['same_as_anchor']}."]
open("results/mixture_fit.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
