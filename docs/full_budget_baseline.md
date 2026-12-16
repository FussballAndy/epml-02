# Full-budget baseline for the data study

This document records how the reference recipe of our data study was designed, and why. It is meant to be cited
in the report (methods and compute table). The runner is `runs/full_budget.sh`; its defaults *are* this baseline.

## 1. Purpose and study design

The project direction we chose is **data sources and quality** (project description §2): *keep the baseline model
and schedule; change what the model is trained on.* We therefore need one reference recipe that

1. spends (almost) the whole budget B = 3·10¹⁸ FLOPs, so that our final model is competitive, and
2. fixes the compute of every stage, so that a data experiment changes **only the data** and every variant is
   compared at exactly the same FLOPs (iso-FLOP comparison).

| Held fixed in every data experiment | Varied by data experiments |
|---|---|
| model (d12), tokenizer (fixed by the course) | pretraining sources and mixture weights (`PT_MIXTURE`, `DATA_CONFIG`) |
| pretraining steps, batch, context, learning rates | selection filters, deduplication, number of shards |
| SFT steps (fixed cap), batch, learning rates | SFT sources and mixture (`SFT_MIXTURE`) |
| RL tokens (fixed pipeline and problems) | — (the RL problems are fixed by the course) |
| evaluation (fixed official solver, greedy) | — |

## 2. Compute allocation

Computed with `python -m scripts.plan_budget --depth 12 --pretrain-tokens 3670016000 --sft-steps 200 --rl-math-tokens 1e7 --rl-code-tokens 1e7`
(F = 6N + 12ndT = 7.74·10⁸ FLOPs per token for d12):

| Stage | Setting | FLOPs | Share of B |
|---|---|---|---|
| Pretraining | 7,000 steps × 512 × 1,024 = 3.67B tokens (33 tokens/param) | 2.840·10¹⁸ | 94.67% |
| SFT | 200 steps × 512 × 1,024 tokens (fixed cap) | 8.11·10¹⁶ | 2.70% |
| RL | 10⁷ math + 10⁷ code tokens | ≈2.09·10¹⁶ (measured 2.116·10¹⁶) | 0.70% (measured 0.71%) |
| **Total** | | **≈2.94·10¹⁸ (measured 2.942·10¹⁸)** | **≈98.1% (measured 98.08%)** |
| C_data | no model-based selection in the baseline | 0 | (not in B) |

The remaining ~1.9% is a safety margin: RL's cost is only known approximately in advance (1.33–1.37 × F per
token according to the course; our RL test measured 1.41 × F on a very short run).

## 3. Decisions

**D1. Model: d12, unchanged.** The course baseline's model. The data direction asks to keep model and schedule
fixed; changing model size would confound data effects with scale effects.

**D2. Spend the budget on pretraining length, not model size.** With the model fixed, the only way to use more
compute in pretraining is more tokens: 7,000 steps instead of 2,520 (33 instead of 12 tokens per parameter; the
whole budget would allow 3.9B tokens). Evidence (table in §4): going from 35% to 96% of B lowered the validation bpb
after SFT from 0.422 to 0.399 and raised python_math from 29.5% to 38.0% (about 2 standard errors).

**D3. Pretraining mixture: the starter kit's example (FineWeb 50%, FineMath 30%, CodeParrot 20%), untuned.** It is
the course's reference point for math+code data, and it already beat the web-only baseline at equal compute
(score 11.2 vs 6.7 at 35% of B, §4). As it is *untuned*, it is a neutral starting point for our data experiments
rather than an already optimized recipe.

**D4. One epoch of every pretraining source.** Shards are chosen so that no source repeats within 7,000 steps
(3.67B tokens ≈ 5.6B document tokens before the packing crops ~35%): FineWeb 6 shards (~4.2B tokens available for
~2.8B needed), FineMath 14 (~1.8B for ~1.7B), CodeParrot all 10 (~1.5B for ~1.1B). Repetition is thereby a
variable we can study, not a hidden confounder. Verified in the training log: all epoch counters stay at 1.

*Correction (2026-12-16; method in `mixture_study.md` §7.4):* the token estimates above are superseded. The loader
balances tokens *read* and discards the cropped tails of documents. The run read 7.36B tokens to train 3.67B, so about
50% was cropped, not ~35%. Measured values (loader state of the checkpoint `d12_math_code_long`; source size =
characters / measured characters per token):

| source | tokens per epoch | tokens read | epochs |
|---|---|---|---|
| FineWeb (`fineweb_6`) | 4.36B (4.40 chars/token) | 3.68B | 0.84 |
| FineMath | 2.44B (3.01 chars/token) | 2.21B | 0.91 |
| CodeParrot | 2.37B (2.06 chars/token; confirmed by an epoch counter) | 1.47B | 0.62 |

The decision holds: every source stays below one epoch. In trained tokens the mixture is about 66 / 27 / 7
(web / math / code), not 50 / 30 / 20.

**D5. FineWeb is built twice.** The fixed tokenizer requires the source `fineweb` to be built with exactly 4 shards
(course §5.3.2, checked by `scripts/tok_train.py`). Pretraining therefore reads `fineweb_6`, the same dataset built
with 6 shards. The course explicitly allows building a dataset several times under different names.

**D6. SFT: a fixed 200 steps (2.7% of B) instead of the baseline's 85 (1.15%).** In SFT, `chat_sft` makes one pass
over the mixture, so its cost normally depends on the mixture size. To keep every data variant at the same
compute, we cap SFT with `--num-iterations 200` and make every mixture slightly *larger* than 200 steps. The
mixture is shuffled across sources (fixed seed), so the cap reads a proportional random subset of it.
We spend more on SFT than the course baseline because the earlier runs showed that the remaining errors are
format- and task-specific (arithmetic and mbpp_easy stay near 0% however long we pretrain, §4), which is what SFT
data addresses, and SFT tokens cost the same per token as pretraining tokens.

**D7. SFT mixture: every catalog SFT source relevant to the evaluation, balanced between math and code.** The score is
½·math + ½·code, so math and code receive the same number of SFT tokens. Token counts were measured with
`python -m scripts.sft_token_stats` (exactly as `chat_sft` renders them, truncated at 1,025 tokens):

| Source | Built rows | Tokens (all rows) | Mean | Epochs in mixture | Tokens used | Targets |
|---|---|---|---|---|---|---|
| gsm8k | 7,100 | 1.26M | 178 | ×4 (as in the course baseline) | 5.0M | gsm8k_easy |
| metamathqa | 233,209 | 52.9M | 227 | ×0.82 | 43.5M | gsm8k_easy, arithmetic |
| mbpp | 446 | 0.07M | 160 | ×8 (as in the course baseline) | 0.6M | mbpp_easy |
| tinygsm_200k | 200,000 | 48.5M | 243 | ×0.6 | 29.1M | python_math |
| magicoder | 37,784 | 25.8M | 683 | ×0.7 | 18.1M | mbpp_easy |
| smoltalk | 46,000 | 33.0M | 717 | ×0.33 | 10.9M | chat format (10%) |
| **Total** | | | | | **107.1M** | math 48.5M / code 47.7M / chat 10.9M |

Packing efficiency was measured on the course baseline's SFT run (43.7M content tokens filled 85 steps of
44.6M token slots, i.e. 98%). Therefore 107.1M tokens fill ≈208 steps, which is more than the 200-step cap, so the
cap always binds. The small human-written sets (GSM8K, MBPP) keep the course baseline's repetition. SmolTalk is
reduced from ~75% of the SFT tokens in the course baseline to 10%: it is not evaluated, but some chat data keeps
the conversation format general. 10% of magicoder rows and 43% of smoltalk rows are longer than the context and
are truncated, as in the course pipeline.

**D8. RL: 10⁷ math + 10⁷ code tokens (0.7% of B).** The RL pipeline and problems are fixed by the course; only the
token counts are ours. RL trains directly on the evaluation's reward (right number / passing program), and the
course example uses this amount. RL is not a data lever for us; it is held fixed. A short test on our
`sft:d12_math_code_long` checkpoint (2·10⁴ + 2·10⁴ tokens) confirmed that it runs on our hardware.

**D9. Checkpoint selection: the final checkpoint of each stage, no selection on the validation suite.** Selecting
among intermediate checkpoints on the 638 validation problems would overfit the validation suite and add noise
to the comparison between data variants. The SFT score is evaluated before RL (`results/<tag>_sft.json`) so that
data effects can be read without RL.

**D10. Reuse of the identical pretraining run.** The baseline's pretraining is identical to that of the earlier
`d12_math_code_long` run (same sources and fingerprints, mixture, steps, seed and code). That checkpoint is reused
(`SKIP_PRETRAIN=1`), which saves ~7 GPU-hours. `runs/full_budget.sh` without options rebuilds everything from scratch.

## 4. Evidence from preliminary runs (validation suite, % accuracy)

| Run | % of B | Validation bpb (after SFT) | arithmetic | gsm8k_easy | python_math | mbpp_easy | Score |
|---|---|---|---|---|---|---|---|
| Course baseline (FineWeb only, 2,520 steps) | 35.2 | 0.434 | 2.5 | 5.4 | 19.0 | 0.0 | 6.7 |
| + math & code mixture (50/30/20) | 35.2 | 0.422 | 3.5 | 9.5 | 29.5 | 2.2 | 11.2 |
| + 7,000 steps (one epoch per source) | 95.8 | 0.399 | 3.5 | 8.8 | 38.0 | 1.1 | 12.9 |
| **Full-budget baseline, after SFT** | 97.4 | 0.353* | 10.0 | 27.2 | 51.0 | 4.4 | **23.2** |
| **Full-budget baseline, after RL (final)** | 98.1 | – | 12.0 | 29.3 | 49.5 | 1.1 | **23.0** |

The first three runs use the course's SFT (85 steps) and no RL. Our reproduction of the course baseline scored
6.7 against the course's reported 8.87; the course notes that runs differ by a few points.
\* Measured on the held-out rows of the new SFT mixture, so it is not comparable with the rows above.

**Observations on the full-budget baseline** (run `slurm_logs/full_budget-5284770.out`, reusing the
`d12_math_code_long` base checkpoint as in D10):

- **The new SFT recipe is the largest single gain.** With the identical base model, it raised the score from
  12.9 to 23.2, far more than the ~3-point significance threshold. It also helped every subset, most of all
  gsm8k_easy (8.8 → 27.2) and python_math (38.0 → 51.0). The two changes (more steps, new mixture) are
  not separated by this run.
- **The 200-step cap bound as planned:** SFT stopped at step 200 within the first pass over the mixture (384,827 rows).
- **RL did not change the score** (23.2 → 23.0, within noise): math went up by about 2 points per subset,
  python_math and mbpp_easy went down by 1.5 and 3.3 points. We keep RL fixed at this setting for
  comparability. Whether it is worth its 0.7% is a post-training question outside our data study.
- **Measured compute:** C_pretrain 2.840·10¹⁸ (94.67%), C_SFT 8.114·10¹⁶ (2.70%), C_RL 2.116·10¹⁶ (0.71%),
  **C_total 2.942·10¹⁸ (98.08%)**, as planned in §2.
- mbpp_easy stays the weakest subset (1–4%) and is a natural target for code-data experiments.

**Noise level.** With 91–200 problems per subset, the score has a standard error of ≈1.1 points (binomial errors of
the four subsets, averaged as in the score). The difference between two runs therefore has a standard error of
≈1.6 points, so we treat differences below ~3 points as not significant. Per-subset changes of 8 points or more
on python_math (n = 200) are significant at about 2σ.

**Pretraining length vs SFT data (added 2026-12-14).** Arm A of the CodeParrot experiment
(`dedup_code_experiment.md` §7.5) is this baseline recipe with 2,520 instead of 7,000 pretraining steps and no RL,
evaluated after SFT, like the row "Full-budget baseline, after SFT" above:

> At our scale, extending pretraining from 2,520 to 7,000 steps (36.8% → 97.4% of B) on the same mixture improved
> bits per byte but not the validation score (22.3 → 23.2, within noise), whereas changing the SFT data on the
> same base model added +10 points. We therefore treat pretraining length as saturated for this model size and
> focus our data experiments on SFT.

Sources and caveats of this statement:
- **"Improved bits per byte":** measured with the course's 85-step SFT (0.422 → 0.399, rows 2 and 3 of the
  table above). The two runs with the new SFT recipe have no bpb measured on a common validation set.
- **"Within noise":** the difference (0.9 points) is well below the ≈1.6-point standard error of a difference.
  There is one run per arm, so this means "no measurable gain", not "no gain".
- **"+10 points":** the long math+code run (12.9) and the full-budget baseline after SFT (23.2) share the same base
  checkpoint (D10). The new SFT changed both the mixture and the number of steps (85 → 200), and the two are not
  separated.
- **"Saturated":** this holds for d12, this mixture and this evaluation. The extra compute does improve language
  modelling, but the validation score seems limited by format and task skills, which SFT teaches.
- *Scope (2026-12-16):* the saturation is specific to this web-heavy mixture. With the math/code mixture M6, the
  same extension from 2,520 to 7,000 steps gained +5.3 points (24.58 → 29.91, `mixture_study.md` §7.5). M6 at
  full budget is our submitted recipe.

## 5. Protocol for the data experiments

A full-budget run takes ~7 h of pretraining plus ~2 h of SFT, RL and evaluation on one L40S, and the class shares a
GPU quota. We therefore follow the course's recommendation of *small-scale experiments that inform large-scale
decisions*:

1. **Pretraining data variants at proxy scale:** `PT_ITERS=2520 RL_TOKENS=0` (35% of B, ~2.5 h). Each variant
   is compared with the baseline recipe at the same proxy scale on validation bpb and on the SFT score.
   The bpb is compared on fixed validation sets that are held out from every arm. The bpb that `base_train` reports
   comes from each run's own mixture, so it is not comparable across arms, and overlapping validation sets bias the
   comparison (`dedup_code_experiment.md` D8 and §7.3).
2. **SFT data variants** reuse a fixed base checkpoint (`SKIP_PRETRAIN=1`) and only change `SFT_MIXTURE`
   (minutes per variant, still 200 steps).
3. The best data recipe is then run once at full budget, with RL, and becomes the submission.

Every variant changes one factor relative to this baseline; the change is recorded by the environment variables
of the run (they are printed in the Slurm log) and its data card.

## 6. Reproduction

```bash
sbatch runs/full_budget.slurm                                   # from scratch (~10 h on one L40S)
TAG=d12_math_code_long SFT_TAG=d12_full_budget SKIP_PRETRAIN=1 \
    sbatch --time=04:00:00 runs/full_budget.slurm               # reusing the identical base checkpoint (D10)
python -m scripts.sft_token_stats gsm8k mbpp smoltalk tinygsm_200k metamathqa magicoder   # table of D7
```

Files: `configs/data/full_budget.json`, `configs/mixtures/full_budget.json`, `runs/full_budget.sh`,
`runs/full_budget.slurm`, `scripts/sft_token_stats.py`.
