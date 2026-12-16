# Pretraining mixture study at d8

This document records the design of the mixture study and its decisions, for the report. The study is submitted
as one chain of Slurm jobs (`bash runs/mixture_study.sh`); results are added in §7 when it has finished.
Configuration: `configs/mixture_study.json`.

## 1. Question

Which proportions of web (`fineweb_6`), math (`finemath`) and code (`codeparrot`) pretraining data maximize the
validation score after SFT? Our baseline uses the course's untuned 50/30/20 (full-budget baseline, D3).
Pretraining length is saturated at our scale (baseline doc §4), and CodeParrot deduplication did not help
(`dedup_code_experiment.md`). That leaves *what* the model reads as the remaining pretraining lever.
*(Later finding, §7.5: the saturation holds only for the baseline mixture. With M6, longer pretraining gained
+5.3 points.)*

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
  *(Corrected in §7.4: at d8, pure CodeParrot (M3) read 1.2 epochs. At d12 proxy scale, pure CodeParrot would read
  ~3.2 and pure FineMath ~1.2 epochs.)*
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
the log's epoch counters will show it. *(Corrected in §7.4: ~3.2 epochs for pure CodeParrot. The chosen M6 read
0.89 epochs of each source, §7.2.)*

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
  of a new mixture, so this study is an analysis for the report. *(Superseded: the full-budget run of M6 did fit,
  and M6 is the final recipe, §7.5.)*

## 7. Results

Jobs (2026-12-15):
- runs: A 5340320, M1 5340321, M2 5340322, M3 5340323, M4 5340324, M5 5340325, M6 5340326, M7 5340327; each took
  about 34 min on an L40S;
- analysis 5340328; d12 transfer 5340329 (2 h 41 min).

All jobs completed. Logs: `slurm_logs/mix_*-<job>.out`. Data: `results/d8_mix_*_sft.json`,
`results/mixture_study_bpb.json`, `results/mixture_fit.{json,md}`, `results/d12_mix_best_proxy_sft.json`,
`results/mixture_transfer_bpb.json`. Compute per d8 run: C_pretrain 1.520·10¹⁷ + C_SFT 3.17·10¹⁶.

### 7.1 d8 results

Sorted by score. Bpb is the base model's, on the fixed val split of each source (2²¹ tokens).

| Point | web / math / code | **Score** | mbpp_easy | python_math | arithmetic | gsm8k_easy | bpb web | bpb math | bpb code |
|---|---|---|---|---|---|---|---|---|---|
| **M6** | 0 / 50 / 50 | **17.8** | 3.3 | 43.0 | 8.5 | 16.3 | 1.497 | 0.828 | 0.574 |
| M2 | 0 / 100 / 0 | 15.8 | 2.2 | 40.0 | 4.5 | 16.3 | 1.474 | **0.797** | 1.366 |
| M4 | 50 / 50 / 0 | 15.5 | 0.0 | 45.0 | 4.0 | 12.9 | 1.158 | 0.865 | 1.335 |
| M5 | 50 / 0 / 50 | 14.0 | 2.2 | 37.0 | 4.0 | 12.9 | 1.139 | 1.295 | 0.610 |
| M3 | 0 / 0 / 100 | 13.5 | 1.1 | 35.5 | 8.0 | 9.5 | 1.937 | 1.526 | **0.453** |
| M1 | 100 / 0 / 0 | 13.5 | 1.1 | 39.5 | 4.5 | 8.8 | **1.121** | 1.501 | 1.726 |
| M7 | 33 / 33 / 33 | 13.3 | 1.1 | 39.0 | 1.0 | 12.2 | 1.170 | 0.878 | 0.638 |
| A (baseline) | 50 / 30 / 20 | 13.3 | 2.2 | 39.5 | 4.0 | 7.5 | 1.151 | 0.899 | 0.698 |

Scores span 13.3–17.8. The noise of a single score is about 1.1 points (SE of a difference about 1.6), so most
points are indistinguishable. Two patterns stand out:
- **The three points without web data (M2, M3, M6) include the two best.** Both of the top two have 50–100% math.
- **Every mixture with FineWeb at ≥ 33% scores ≤ 15.5.** A and M7, the two most "balanced" mixtures, are the worst.

**Fit (rule of §3).** LOO RMSE for the score: mean only 1.73, linear Scheffé 1.84, quadratic 13.6. No mixture model
predicts the score better than its mean.

*Why the quadratic LOO is so large (it is not a bug):* with 8 points and 6 parameters, leaving out a vertex (M1, M2
or M3) means predicting a pure source from 7 points that all contain less of it. That is an extrapolation outside the
convex hull of the remaining points, so the pure-source coefficient is barely constrained. The three vertex folds
have errors of +18.7, +22.6 and +22.6 points and dominate the RMSE. Without them the quadratic LOO RMSE is 4.8, still
worse than the mean (1.73), so the conclusion does not depend on the vertex folds. Per-fold errors reproduced with
an independent least-squares fit. With the noise of single d8 runs, the eight points do not support a smooth
response surface. So, by the pre-registered rule, the transfer mixture is the **best observed point, M6 (0 / 50 /
50)**, not a model optimum. The bpb surfaces, which are far less noisy, are well fitted by the quadratic model (LOO
RMSE 0.14 for web and 0.19 for math, vs 0.31 and 0.33 for the mean). Each source's bpb is, as expected, lowest where
its share is highest. The bpb optima do not tell us which mixture *scores* best: the math family is the closest
link, and its linear model is the only informative score model (LOO 2.10 vs 2.34 for the mean), with its optimum at
pure FineMath.

### 7.2 d12 transfer (D7)

M6 trained at d12 proxy scale (2,520 steps, same SFT, no RL), compared with the baseline mixture A at the same
scale (`d12_fb_proxy`):

| d12 proxy (36.8% of B) | mbpp_easy | python_math | arithmetic | gsm8k_easy | code family | math family | **final** |
|---|---|---|---|---|---|---|---|
| A 50 / 30 / 20 | 4.4 | 52.5 | 4.5 | 27.9 | 28.4 | 16.2 | 22.32 |
| **M6** 0 / 50 / 50 | **7.7** | **55.5** | **12.0** | 23.1 | **31.6** | **17.6** | **24.58** |

A family score is the mean of its two subsets, and the final score is the mean of the two families. Each subset is
therefore 25% of the final score.

| d12 base model bpb | web | math | code |
|---|---|---|---|
| A | **1.042** | 0.777 | 0.578 |
| M6 | 1.379 (+32%) | **0.709** (−9%) | **0.461** (−20%) |

**Reading:**
- **Direction:** M6 beats A at d12 by **+2.3 points** (24.6 vs 22.3). The direction of the d8 result holds: at d8
  the gap was +4.5.
- **Size:** the gap is below the pre-registered 3-point threshold (§4), so by our rule the transfer is *not
  established at our resolution*. +2.3 is about 1.4 SE of a difference, suggestive but not significant.
- **Where it comes from:**
  - mbpp_easy rises from 4 to 7 of 91. That is the largest mbpp_easy count of any of our models, at about a third
    of the budget. It is the only lever that has moved mbpp_easy at all (cf. `sft_code_rl_ablation.md` §7.5).
  - python_math +3.0 and arithmetic +7.5.
  - gsm8k_easy −4.8 (−7 problems). Word problems are the subset most likely to need general (web) language.
- **Bpb:** dropping web data costs 32% bpb on web text, but improves math and code bpb by 9% and 20%. Our score
  does not measure general language, so it does not penalize that loss. A model for general use would.
- **Repetition:** at d12 proxy scale M6 reads each source for less than one epoch (log epoch counters: finemath = 1,
  codeparrot = 1 at the end; 0.89 epochs of CodeParrot by §7.4), so there is no repetition confound.

### 7.3 Conclusions

1. **The course's 50/30/20 mixture is not a good choice for a math/code score.** It is among the worst of eight
   mixtures at d8, and it loses to 0/50/50 at d12 as well (+4.5 and +2.3 points).
2. **Web data is not needed for this evaluation.** The best mixtures at d8 and at d12 have no FineWeb. The
   FineMath + CodeParrot mixture gives the best mbpp_easy and python_math we have measured. The price is general
   language ability (web bpb +32%), which the score does not measure. The report must state this trade-off.
3. **A response-surface model is not identifiable from single d8 runs.** The noise (≈1.1 points) is as large as the
   differences between mixtures. Replicates (seeds), or a larger proxy, would be needed for a Scheffé fit. The bpb
   surfaces fit well, which confirms that the design itself is sound.
4. **Transfer d8 → d12:** same direction and same winner over the anchor, smaller gap (+4.5 → +2.3). This is
   consistent with mixture rankings transferring across scale (RegMix), but our evidence is one comparison at d12.
5. **Full budget (§7.5): M6 is our final recipe.** 31.93 after math-only RL, against 24.27 for the baseline
   recipe with the same RL (+7.7). It reads CodeParrot about 2.5 times and FineMath about 2.4 times (§7.4). The
   repetition did not prevent a large gain from full-length pretraining (+5.3 over the M6 proxy).
6. **Mixture weights are shares of the tokens *read*, not of the tokens *trained on*** (§7.4). The baseline's
   "20% code" is about 7% of its trained tokens, and M6's "50% code" about 28%. Every mixture in this study must be
   reported with both numbers.
7. **Mixture matters more than compute at the proxy scale.** The M6 proxy (24.58 after SFT, 36.8% of B) already
   matches the full-budget baseline recipe (23.15 after SFT, 97.4% of B) with about 2.6 times less compute. Both
   are compared after SFT, so the stages are the same. The difference (+1.4) is within noise (SE of a difference
   ≈ 1.6), so "matches", not "beats". At full budget, M6 then clearly beats it (§7.5: +6.8 after SFT).

### 7.4 What the model actually trains on: mixture weights vs trained tokens

*Added after the results, while the full-budget M6 run was being planned; not part of the pre-registered design.*

**Mechanism.** The pretraining loader (`nanochat/dataloader.py`, `tokenizing_distributed_data_loader_bos_bestfit`)
packs documents into rows of 1,025 tokens:
- each row starts with BOS and is filled with whole documents chosen by best fit;
- when no buffered document fits the remaining space, the shortest one is cropped to fill the row, and the rest of
  that document is **discarded** (`doc[:remaining]`);
- the mixture sampler balances `source_tokens`, the full tokenized length of every document *read*, cropped tails
  included (the loader's docstring: "token proportions ... measured before packing").

A source of long documents therefore loses a large part of every document. It still gets its full nominal share of
tokens read, but a much smaller share of tokens trained.

**Measurement.** Every base checkpoint stores the loader state with the tokens read per source
(`meta_*.json`, `dataloader_state_dict.tokens`). The number of tokens trained is steps × batch × 1,024. The two
pure-source d8 runs give each source's *yield*, the fraction of read tokens that is trained on:

| run | source | tokens read | tokens trained | yield |
|---|---|---|---|---|
| M3 (d8, 1,920 × 256 × 1,024) | CodeParrot | 2.853B | 0.503B | **0.176** |
| M2 (d8, same) | FineMath | 1.128B | 0.503B | **0.446** |
| d12_math_code_long (7,000 × 512 × 1,024) | FineWeb (solved from the other two) | 3.681B | 2.426B | ≈ **0.66** |

Context: CodeParrot files average 10.4K characters, about 5,000 tokens at 2.06 characters per token. Our FineWeb
tokenizer is inefficient on code (FineMath: 3.01 characters per token). Most CodeParrot files are therefore cropped
to the first row-sized piece.

**Validation.** The d8 yields predict the d12 M6 proxy without any fitting: 2.122B × 0.176 + 2.122B × 0.446 =
1.320B tokens trained, against 1.321B actual (2,520 × 512 × 1,024). M3's epoch counter also gives the size of
CodeParrot directly: one epoch = 2.853B × 1,598 / 1,920 = **2.37B tokens read** (the counter turns 2 at step 1,598).
That agrees with the 2.37B estimated from its 4.88B characters.

**Trained-token composition** (yields applied to the tokens read):

| mixture | nominal web / math / code (tokens read) | trained web / math / code |
|---|---|---|
| A, baseline (d12 full budget) | 50 / 30 / 20 | **66 / 27 / 7** |
| M6 (d12 proxy) | 0 / 50 / 50 | **0 / 72 / 28** |
| M3 | 0 / 0 / 100 | 0 / 0 / 100 |
| M7 | 33 / 33 / 33 | ≈ 52 / 35 / 14 |

**Repetition, corrected.** Epochs depend on tokens *read*, so they are higher than our earlier estimates, which
divided tokens *trained* by a guessed source size:
- d8 study (D3): the claim "every source is read for less than one epoch" was wrong for M3. It read CodeParrot
  1.2 times (epoch 2 from step 1,598). All other d8 points stayed below one epoch.
- d12 proxy M6: 0.89 epochs of each source.
- **Full-budget M6** (7,000 steps): 3.670B / (0.176 + 0.446) = 5.90B tokens read per source, so about **2.5 epochs
  of CodeParrot** and about 2.4 epochs of FineMath (FineMath size estimated from characters: ~2.44B tokens). Because
  cropping keeps the *start* of a file, later epochs mostly re-read the same file openings. Up to ~4 epochs,
  repetition is close to fresh data in Muennighoff et al. (2023), so we expect a small effect. We have not measured it.

**Consequences:**
1. **Interpretation of the study.** The mixture axes are shares of tokens read. The comparison of *recipes* stays
   valid: each point is a reproducible loader setting, and the ranking holds. But "0/50/50 is best" means
   "72% math / 28% code of trained tokens is best". The report has to say so.
2. **The baseline is less code-heavy than its config suggests.** 7% code, not 20%.
3. **No-repetition variant of M6.** Stopping when CodeParrot is used up would take 2.37B × (0.176 + 0.446) = 1.48B
   tokens trained, about 2,800 steps (C_pretrain ≈ 1.14·10¹⁸, 38% of B). The d12 proxy M6 (2,520 steps, 0.89 epochs,
   24.58 without RL) is very close to that run. On the baseline mixture, going from proxy length to full budget added
   +0.9, within noise (`full_budget_baseline.md` §4). **Expectation:** the full-budget M6 scores about the same as the
   proxy M6, for about 2.7 times the compute. Test: compare `results/d12_final_sft.json` with 24.58 (both SFT, no RL).
   **Refuted by the full-budget run (§7.5): 29.91 vs 24.58.**
4. **Lever not used (future work).** `nanochat/dataloader.py` is not on the do-not-modify list. Putting cropped
   remainders back into the buffer would raise CodeParrot's yield from 0.18 towards 1. That is about 5.6 times more
   distinct code per epoch, and the mixture weights would then mean trained shares. It is a training-code change, too
   late to evaluate before the deadline.

### 7.4b What the model sees of a code file (packing replay)

*Added 2026-12-16 after a review comment, to connect §7.4 with the dedup analysis and M6's repetition.*

**Method.** `scripts/packing_analysis.py` replays the loader's packing (§7.4) on the token lengths of 12,000 real
documents per source (`results/packing_analysis.json`). The setup matches the loader: rows of 1,025 tokens, a buffer
of 1,000 documents, best fit, otherwise crop the shortest. The replay runs in steady state: 600K documents read, with
replacement, and a burn-in, because a finite stream biases the yield through documents left in the buffer.
**Validation:** replayed yields CodeParrot 0.182 and FineMath 0.458, against 0.176 and 0.446 measured from the
checkpoints.

**How CodeParrot files are used** (M6 replay):

| | CodeParrot | FineMath |
|---|---|---|
| documents longer than one row (1,025 tokens) | 75% (they hold 97% of the tokens) | 45% (80%) |
| documents used whole | 14% | 31% |
| documents cropped to an opening | 86% | 69% |
| median trained length of a cropped document | 1,025 (a full row); 10th percentile 253 | 1,025; 10th percentile 90 |
| share of trained tokens that are cropped openings | 87% | 68% |
| tokens beyond the first row of their file: **never trainable** | **81.6%** | 52.3% |
| for files longer than a row: the opening's share of the file | 38% (mean) | 56% |

**What the trained openings contain** (CodeParrot; token shares by line type; docstrings found with Python's
tokenizer):

| | comments | docstrings | imports | blank | other code |
|---|---|---|---|---|---|
| **trained openings** | 15.2% | 11.4% | 6.6% | 1.3% | **65.5%** |
| whole files | 8.5% | 9.6% | 1.9% | 1.1% | 78.9% |
| discarded remainders | 6.3% | 9.1% | 0.3% | 1.1% | 83.3% |

47% of the files have a licence or copyright notice in their first 40 lines.

**The connected picture (for the report):**
1. **The loader trains on file openings.** About 82% of CodeParrot's tokens lie beyond the first 1,024 tokens of
   their file and are never trained, in any epoch. Cropping always keeps the start of a file, so a second or third
   epoch re-trains the same openings (the crop length varies, the start does not).
2. **Openings are enriched in boilerplate.** Comments, docstrings and imports make up 33% of the trained code tokens,
   against 16% in the discarded remainders. Licence headers are common (47% of files). Function bodies, the kind of
   code MBPP asks for, are under-represented relative to the whole files (65.5% vs 78.9% "other code").
3. **This explains why near-dedup could not help much** (`dedup_code_experiment.md`). Near-dedup removes whole
   near-copied *files*. The boilerplate the model actually trains on is mainly the header of every *distinct* file,
   which no deduplication removes. On top of that, the proxy arms trained only about 0.09B code tokens each.
4. **M6's repetition is repetition of openings.** At full budget M6 reads CodeParrot about 2.5 times: the trained
   openings are seen about 2.5 times, the remaining ~82% never. The full-budget gain (§7.5) came despite this.
   Unique code would probably not have been the limit: most of the available code is never trained anyway.
5. **Lever (future work, §7.4 consequence 4).** Returning cropped tails to the buffer in `nanochat/dataloader.py`
   would make the trained code look like the whole files: fewer headers, more function bodies, and about 5.6 times
   more distinct code per epoch. Our data suggests this, rather than more or cleaner files, is the main untapped
   code lever. We also think it may help mbpp_easy, but that is a hypothesis; we have not tested it.

### 7.5 Full-budget run of M6 (the final recipe)

Job 5342463 (`runs/final.sh`, now renamed `runs/experiment.sh` as the project description requires: M6 at full budget, baseline SFT mixture, math-only RL 2e7 + 0; 7 h 23 min on one
L40S, faster than the 10.5 h we estimated). `runs/full_budget.sh` is unchanged as the baseline. Results:
`results/d12_final_{sft,rl}.json`, package `submission_final/`.

| model | pretraining | C_total (of B) | mbpp_easy | python_math | arithmetic | gsm8k_easy | **final** |
|---|---|---|---|---|---|---|---|
| full-budget baseline, SFT | 50/30/20, 7,000 steps | 97.4% | 4.4 | 51.0 | 10.0 | 27.2 | 23.15 |
| full-budget baseline + math-only RL (R1) | 50/30/20, 7,000 steps | 98.1% | 1.1 | 52.5 | 11.5 | 32.0 | 24.27 |
| M6 proxy, SFT | 0/50/50, 2,520 steps | 36.8% | 7.7 | 55.5 | 12.0 | 23.1 | 24.58 |
| **M6 full budget, SFT** | 0/50/50, 7,000 steps | 97.4% | 4.4 | **63.5** | 15.0 | 36.7 | **29.91** |
| **M6 full budget + math-only RL (submitted)** | 0/50/50, 7,000 steps | **98.07%** | 3.3 | 60.5 | **26.5** | **37.4** | **31.93** |

All scores are L40S evaluations, single runs.

**Findings:**
1. **M6 at full budget beats the baseline recipe by +6.8 points after SFT (29.91 vs 23.15) and by +7.7 points after
   RL (31.93 vs 24.27).** This is 4–5 SE of a difference, the largest effect in our study, and far beyond the
   3-point threshold.
2. **Our prediction in §7.4 (3) was wrong.** We expected the full-budget M6 to score about the same as the proxy M6
   (24.58), by analogy with the baseline mixture, which gained only +0.9 from 2.8× more pretraining. M6 instead
   gained **+5.3** (24.58 → 29.91). Longer pretraining pays off for the math/code mixture but hardly for the
   web-heavy one. A plausible reading: web text, 66% of the baseline's trained tokens, saturates the score early,
   while more math and code keeps improving it at d12. This is an interpretation; we have no intermediate
   checkpoints to test it.
3. **About 2.5 epochs of repetition did not prevent the gain.** The epoch counters confirm the §7.4 prediction:
   CodeParrot starts its 2nd epoch at step 2,824 (predicted ≈ 2,800) and its 3rd at 5,651. FineMath starts its 2nd
   at 2,880 and 3rd at 5,762. More than half of the training therefore re-reads data, as predicted, and the gain
   came anyway (consistent with Muennighoff et al. 2023 for ≤ 4 epochs). Whether *unique* data would have been even
   better cannot be tested: the catalog has no more CodeParrot.
4. **Math-only RL adds +2.0 on top of M6** (29.91 → 31.93). This time mainly arithmetic improves (15.0 → 26.5).
   python_math and mbpp_easy drop slightly (−3.0, −1 problem), as with the baseline. It agrees with the RL decision
   in `sft_code_rl_ablation.md` §7.3.
5. **mbpp_easy stays low (3–4 of 91).** The proxy's 7 of 91 did not carry over. mbpp_easy remains the weakest
   subset in every recipe.

**SFT vs RL checkpoint, checked before choosing the package** (added after a review comment). Math-only RL had two
possible side effects on the baseline: more mbpp_easy truncation loops (13 → 23) and fewer mbpp_easy problems solved
(4 → 1) (`sft_code_rl_ablation.md` §7.2–7.3). To check them, both final checkpoints were re-evaluated with
per-problem outputs (job 5351281, on MIG; same hardware for both, so the comparison is paired; MIG scores 29.99 and
31.82 vs L40S 29.91 and 31.93, §7.1 of the ablation doc):

| subset | RL gains | RL loses | McNemar p |
|---|---|---|---|
| mbpp_easy | 2 | 2 | 1.00 |
| python_math | 16 | 19 | 0.74 |
| **arithmetic** | **27** | **8** | **0.002** |
| gsm8k_easy | 18 | 19 | 1.00 |
| all | 63 | 48 | 0.18 |

| mbpp_easy failures (n = 91) | correct | truncated | syntax | runtime | wrong answer |
|---|---|---|---|---|---|
| M6 SFT | 4 | 11 | 3 | 23 | 47 |
| M6 + math-only RL | 4 | 12 | 7 | 26 | 41 |

- **RL's gain is arithmetic, and it is significant** (p = 0.002). It is the only significant per-subset change of
  any RL variant in our study. No subset gets significantly worse.
- **No truncation blow-up on M6.** Truncation loops are unchanged (11 → 12), unlike on the baseline (13 → 23).
  mbpp_easy keeps its 4 solved problems on this hardware (L40S: 4 → 3).
- **The proxy's mbpp_easy result (7 of 91) was already lost before RL.** The full-budget M6 SFT model solves 4. The
  difference from the proxy comes from the longer pretraining or from noise, not from RL.
- **Decision confirmed:** package the RL checkpoint (`rl:d12_final`), as `submission_final/` does.

**Correction to §7.4 (3):** the "no-repetition variant at 38% of B" would *not* give the same score. The proxy
(36.8% of B) is 5.3 points below the full run. Stopping early to avoid repetition would cost score, so the
full-budget recipe is the right choice for this mixture.
