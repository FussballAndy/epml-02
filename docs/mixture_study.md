# Pretraining mixture study at d8

This document records the design of the mixture study and its decisions, for the report. The study is submitted
as one chain of Slurm jobs (`bash runs/mixture_study.sh`); results are added in §7 when it has finished.
Configuration: `configs/mixture_study.json`.

## 1. Question

Which proportions of web (`fineweb_6`), math (`finemath`) and code (`codeparrot`) pretraining data maximize the
validation score after SFT? Our baseline uses the course's untuned 50/30/20 (full-budget baseline, D3).
Pretraining length is saturated at our scale (baseline doc §4), and CodeParrot deduplication did not help
(`dedup_code_experiment.md`). That leaves *what* the model reads as the remaining pretraining lever.

## 2. Design

| Point | FineWeb | FineMath | CodeParrot | Role |
|---|---|---|---|---|
| A | 50% | 30% | 20% | anchor: the baseline mixture |
| M1 | 100% | 0% | 0% | vertex |
| M2 | 0% | 100% | 0% | vertex |
| M3 | 0% | 0% | 100% | vertex |
| M4 | 50% | 50% | 0% | edge midpoint |
| M5 | 50% | 0% | 50% | edge midpoint |
| M6 | 0% | 50% | 50% | edge midpoint |
| M7 | 33.3% | 33.3% | 33.3% | centroid |

**D1. Simplex-lattice {3,2} + centroid.** These seven points (M1–M7) are the standard design for mixture
experiments. They cover the whole simplex and support a quadratic Scheffé model, which captures the effect of
each source and of each pair. Fitting a model over all points smooths the evaluation noise (≈1.1 points per
score), which pairwise comparisons cannot, and allows *predicting* the best mixture rather than only picking the
best of the tried ones. This is the idea of data-mixing laws and of regression-based mixture selection with small
proxy models (e.g. RegMix).

**D2. Anchor A.** The baseline mixture is an eighth point. It ties the study to our other runs, and it is not part of
the lattice, so it also checks the fitted model at an interior point.

**D3. d8 proxy instead of d12.**

| | d12 proxy (earlier experiments) | d8 (this study) |
|---|---|---|
| Scaling params | 110M | 42M |
| Pretraining | 2,520 steps × 512 seqs = 1.32B tokens | 1,920 steps × 256 seqs = 0.50B tokens |
| Tokens per parameter | 12 | 12 |
| Compute per run | 36.8% of B | 6.1% of B (pretraining 1.52·10¹⁷, SFT 3.17·10¹⁶) |
| Wall time (L40S) | ~2.7 h | expected < 1 h (measured: 256K tokens/s on a 2/7 H100 slice) |

The reasons for the smaller model:
- **Time:** the study fits in the time left before the deadline.
- **Same training regime:** the tokens-per-parameter ratio is the same as in our d12 proxy runs. Steps and batch
  size are the planner's for d8 at 12 tokens/param (`plan_budget --depth 8 --tokens-per-param 12`).
- **No repetition confound:** even the pure mixtures need only ~0.8B document tokens, so every source is read
  for less than one epoch. At d12 proxy scale, pure FineMath would need ~1.1 and pure CodeParrot ~1.35 epochs.
- **Standard practice:** mixtures are commonly chosen with small proxy models (DoReMi, RegMix). Whether the choice
  transfers to d12 is tested explicitly (D7).

**D4. Everything except the mixture is fixed:**
- the d8 architecture, tokenizer, learning rates (muP-style scaling by nanochat) and data order;
- the same SFT as all our recent runs: mixture, 200 steps, **512** sequences per step (set explicitly, because SFT
  otherwise inherits d8's pretraining batch of 256 and would read half the SFT tokens);
- no RL, and the same evaluation.

The sources are those of the full-budget baseline, unfiltered.

**D5. Metrics:**
- **Primary:** the validation score after SFT, which is what we optimize.
- **Secondary:** bpb of each base model on the *same* validation sets of `fineweb_6`, `finemath` and
  `codeparrot`. All runs use the same unfiltered sources, so these sets overlap with no run's training data (the
  problem of the dedup experiment, `dedup_code_experiment.md` §7.3, does not arise).

  Bpb is much less noisy than a score over 638 problems and should follow the mixture smoothly even at d8, where
  some subsets (mbpp_easy, arithmetic) may be near 0%. Comparing the optimum of the bpb models with that of the
  score model shows whether "lowest math/code loss" and "best downstream score" agree.

## 3. Choice of the transfer mixture (fixed before the results)

`scripts/mixture_fit.py`, after all runs (D6):
1. Fit three models of the score on all points with results: the mean only, the linear Scheffé model (3
   parameters) and the quadratic Scheffé model (6 parameters). Compare them by leave-one-out RMSE.
2. If the better mixture model has a lower LOO RMSE than the mean, the chosen mixture is that model's argmax over
   the simplex (5% grid). Otherwise the fit carries no information, and the chosen mixture is the best *observed*
   point.
3. If the chosen mixture equals the anchor A (within one grid step), the transfer run is skipped, because its d12
   result exists already (`d12_fb_proxy`, 22.3).

The rule was tested on synthetic results with a known optimum (quadratic score surface with optimum at 0/53/47,
noise σ = 1 point). It selected the quadratic model (LOO RMSE 2.0 vs 4.0 for the mean) and found 0/55/45. Only
the score drives the choice; bpb fits are reported, not used.

## 4. Transfer check (D7)

The chosen mixture is trained once at d12 proxy scale (2,520 steps, same SFT, no RL; job `mix_transfer_d12`) and
compared with the existing d12 run of the baseline mixture (22.3) on the score and on bpb on the same validation
sets.
- **If the d8 advantage holds at d12** (Δ ≥ 3 points), the mixture choice transfers across scale. That is a
  finding for the report, and the mixture would be the one to use at full budget.
- **If it does not hold,** we report that the d8 proxy does not predict d12 at our resolution.

The transfer mixture may read a source for more than one epoch at d12 (pure CodeParrot would read ~1.35 epochs);
the log's epoch counters will show it.

## 5. Automation

Submitted once with `bash runs/mixture_study.sh`; nothing has to be watched.
1. **Eight runs** (`runs/full_budget.slurm` with `DEPTH=8 PT_ITERS=1920 PT_BATCH=256 SFT_BATCH=512 RL_TOKENS=0
   PACKAGE=0`). The per-user limit of 4 GPUs makes Slurm run them in two waves by itself.
2. **Analysis** (`mix_analysis`), dependency `afterany` on all eight, so it also runs if a point failed. It
   computes bpb (`scripts/base_bpb.py`, which skips models that do not exist), then the fit, which needs at least
   4 points with results. It writes `results/mixture_study_bpb.json`, `results/mixture_fit.{json,md}` and
   `configs/mixtures/mixture_best.json`.
3. **Transfer** (`runs/mixture_transfer.slurm`), dependency `afterok` on the analysis. It reads
   `mixture_best.json` *when it starts*, so the mixture can be chosen by a job that has not run yet at submission
   time.

Steps 2 and 3 send an e-mail at their end (Slurm `--mail-type=END,FAIL`). Before submission, a short test run on a
GPU slice checked d8 pretraining with batch 256, SFT with batch 512 on the d8 checkpoint, and evaluation.

**Storage:** checkpoints are kept on scratch (`/scratch/brodner/nanochat_checkpoints`, symlinked from
`$NANOCHAT_BASE_DIR`) to stay within the 100 GB home quota.

## 6. Limitations

- **One run per point.** `base_train` has no seed option, so variance between seeds is not measured. The model fit
  across points is the main defence against noise, and its LOO error is reported.
- **Few points for the model.** With 8 points, the quadratic model has 2 residual degrees of freedom, and each LOO
  fold leaves 1. The LOO comparison with the linear and mean-only models (D6) guards against overfitting; it does
  not remove the uncertainty.
- **Possible floor effects at d8:** scores of near 0% on some subsets carry little information, which is why bpb
  is reported as well.
- **The full-budget submission keeps the baseline mixture.** The deadline does not leave time for a full-budget run
  of a new mixture, so this study is an analysis for the report.

## 7. Results

*Pending. Submitted 2026-12-15:*
- *runs: A 5340320, M1 5340321, M2 5340322, M3 5340323, M4 5340324, M5 5340325, M6 5340326, M7 5340327;*
- *analysis 5340328; d12 transfer 5340329.*

*Logs: `slurm_logs/mix_*-<job>.out`, `slurm_logs/mix_analysis-5340328.out`, `slurm_logs/mix_transfer_d12-5340329.out`.*
