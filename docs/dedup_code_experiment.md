# Experiment: near-deduplication of CodeParrot

This document records the design of the experiment and its decisions, for the report. It follows from the
near-duplicate analysis (`docs/near_dedup_analysis.md` §6.6): CodeParrot has 22–27% near-duplicate documents
(33–37% of its characters), above our pre-registered 20% threshold for a training experiment. Results are added in
§7 when the runs have finished.

## 1. Hypothesis

**H.** Removing near-duplicates from CodeParrot improves the code ability of the model at equal compute. The
expected mechanism is that the model reads less repeated boilerplate (generated Sphinx `conf.py` files, OpenERP
module headers, licence texts) and more distinct code in its 20% code share. Hernandez et al. (2022) found that a
small fraction of data repeated many times hurts disproportionately, and CodeParrot has 12 verified clusters with
more than 100 copies.

**Predictions:**
- The code family score, and mbpp_easy in particular, goes up.
- Bpb on deduplicated code (`codeparrot_dedup` val) goes down.
- Bpb on FineWeb and FineMath does not change, because their share and data are unchanged.
- Bpb on the original CodeParrot val split may go *up*, because that split still contains the boilerplate the
  dedup model saw less often. This would not be a sign of worse code ability.

## 2. Design: one factor, equal compute

| | A: baseline (proxy) | B: dedup (proxy) |
|---|---|---|
| Pretraining data | `fineweb_6` 50%, `finemath` 30%, `codeparrot` 20% | `fineweb_6` 50%, `finemath` 30%, **`codeparrot_dedup`** 20% |
| Everything else | identical: d12, 2,520 steps × 524,288 tokens, tokenizer, seed, SFT (same mixture, 200 steps), no RL, evaluation | |
| Checkpoint tag | `d12_fb_proxy` | `d12_dedup_proxy` |
| Compute | C_pretrain 1.022·10¹⁸ + C_SFT 8.11·10¹⁶ = 36.8% of B | identical |

**D1. Proxy scale (2,520 pretraining steps, 35% of B) instead of full budget.** This follows the protocol of the
full-budget baseline (§5 there). A run takes ~3 h instead of ~9 h, so both arms fit in the time left before the
deadline. The scale is that of the course baseline (12 tokens per parameter). The result informs the full-budget
decision, but does not prove that the effect transfers (see §6).

**D2. The baseline is re-run at proxy scale (arm A).** None of our earlier 2,520-step runs uses the baseline's
current data: they used 4/5/4 shards and the course's 85-step SFT. A comparison must differ in exactly one factor,
so arm A is the full-budget recipe with `PT_ITERS=2520`.

**D3. Proportions stay at 20% code.** Deduplication changes *which* code documents are read, not how many code
tokens. Changing the share as well would confound two factors.

**D4. No RL** (`RL_TOKENS=0`) in either arm. RL is fixed and not a data lever. At full budget it did not change
the score (23.2 → 23.0), so leaving it out saves ~1 h per arm without biasing the comparison.

**D5. Epochs.** Arm B needs ~0.26B code training tokens (≈0.4B document tokens before the packing crops). After
dedup, CodeParrot still has ~1.0B tokens (~1.5B before). Both arms therefore read every source for less than one
epoch, so repetition does not confound the comparison. At full budget, deduplicated CodeParrot would be read
~1.1 times (`near_dedup_analysis.md` §6.6), which must be considered if B wins.

*Correction (2026-12-16; `mixture_study.md` §7.4):* the estimates above are superseded by the checkpoints' loader
state. The conclusion (no repetition in either arm) holds:
- **Arm A** read 0.530B tokens of `codeparrot` (2.37B per epoch, 22%).
- **Arm B** read 0.527B tokens of `codeparrot_dedup` (1.65B per epoch, 32%).
- **Trained code tokens** were only about 0.09B per arm, at CodeParrot's yield of 0.176, not ~0.26B.
- **At full budget** the deduplicated source would be read about 0.89 times, not ~1.1.

## 3. The filter

`my_filters.py:codeparrot_near_dedup`, declared in `configs/data/dedup_code.json` as source `codeparrot_dedup`
(the same 10 CodeParrot shards). It uses the parameters of the analysis: word 5-grams, 112 MinHash values
(datasketch, seed 1), LSH 14 × 8, estimated Jaccard ≥ 0.75.

**D6. Streaming keep-first, without chaining.** The pipeline calls the filter on every document in a fixed order,
in one process. A document is dropped if an earlier *kept* document is a near-duplicate (LSH candidate with
estimated Jaccard ≥ 0.75). Only kept documents enter the index. This addresses the main limitation of the
analysis (`near_dedup_analysis.md` §6.8): a file is never dropped only because it resembles a file that was itself
dropped, so chains of A≈B≈C do not remove distinct files. Removal should therefore be at most the verified rate of
the analysis (22%). The filter logs its running removal rate, and the build manifest records the exact count
(`filtered`).

**D7. Allowed by the rules, no declared compute.** The filter only selects whole documents from a catalog dataset
and does not change text (rules 2–4). It is deterministic, so the data fingerprint can be rebuilt by the graders.
It uses no model, so `data_flops = 0`. It runs before the pipeline's exact deduplication and decontamination,
which are unchanged.

## 4. Metrics

1. **Primary:** the validation score after SFT (`results/d12_{fb,dedup}_proxy_sft.json`), and its code
   family and mbpp_easy, the targets of the hypothesis.
2. **Secondary:** bpb of both base models on the **same** validation sets: `fineweb_6`, `finemath`, `codeparrot`
   and `codeparrot_dedup` (`scripts/base_bpb.py`, 2²¹ tokens per set, `results/dedup_code_bpb.json`).

   **D8.** The bpb that `base_train` reports is measured on the validation split of each run's own mixture. Arm
   B's code validation split differs from arm A's (it is drawn after filtering), so that number is not
   comparable between arms. Evaluating both models on all four fixed sets is.
   *(Found after the run, see §7.3: the two code validation sets overlap with the other arm's training data, so
   the code rows of this comparison are biased.)*

## 5. Decision rule (fixed before the results)

The score's standard error is ≈1.1 points, so the difference between two runs has a standard error of ≈1.6 points
(full-budget baseline §4).
- **Δ score ≥ +3 points (B better):** adopt the CodeParrot dedup for the full-budget run, accepting ~1.1 epochs of
  deduplicated CodeParrot there.
- **|Δ| < 3:** inconclusive. Keep the baseline: it is simpler and needs no repetition at full budget. Report the
  bpb and per-subset effects as evidence.
- **Δ ≤ −3:** reject; report as a negative result.

## 6. Limitations

- **One seed per arm.** Run-to-run variance of training is not measured. Only differences above the evaluation
  noise threshold are interpreted.
- **Proxy-to-full-budget transfer is assumed.** At full budget the dedup arm would repeat code data (D5), which
  this experiment does not test.
- **Removal is not only redundancy.** Licence-dominated short files count as duplicates although their code
  differs (`near_dedup_analysis.md` §6.8).

## 7. Results

Submitted with `bash runs/dedup_code_experiment.sh` on 2026-12-14:
- A = job 5322118 (2 h 41 min, `slurm_logs/proxy_baseline-5322118.out`)
- B = job 5322122 (2 h 55 min, `slurm_logs/proxy_dedup_code-5322122.out`)
- C = job 5322123 (bpb comparison, `slurm_logs/proxy_bpb-5322123.out`)

Both arms completed with identical compute (C_total 1.104·10¹⁸, 36.8% of B), and every source was read for less
than one epoch (all epoch counters 1).

### 7.1 The filter

The filter removed **104,560 of 477,028 CodeParrot files (21.9%)**, leaving 370,468 training documents. The
running rate rose from ~20% to 21.9% as the index grew. This total includes the 4,750 exact duplicates that the
pipeline would otherwise remove, because the filter runs first and catches them. Near-duplicates alone are
therefore ≈99.8K (21.2% of the exactly deduplicated source), slightly below the analysis's verified 22.4%. That
gap is as expected (D6): the streaming filter does not chain.

### 7.2 Validation suite after SFT (primary metric, % accuracy)

| Arm | arithmetic | gsm8k_easy | python_math | mbpp_easy | Math | Code | **Score** |
|---|---|---|---|---|---|---|---|
| A: baseline (proxy) | 4.5 | 27.9 | 52.5 | 4.4 | 16.2 | 28.5 | **22.3** |
| B: CodeParrot dedup (proxy) | 3.5 | 21.8 | 50.5 | 2.2 | 12.6 | 26.4 | **19.5** |
| Δ (B − A) | −1.0 | −6.1 | −2.0 | −2.2 | −3.6 | −2.1 | **−2.8** |

- **The score difference is below the 3-point threshold of the decision rule.** Δ = −2.8 with an estimated standard
  error of the difference of ≈1.6 (≈ −1.8σ).
- **The code family, the target of the hypothesis, did not improve.** python_math went down by 2.0 points
  (4 problems of 200) and mbpp_easy by 2.2 (2 problems of 91).
- **The largest change is in gsm8k_easy (−6.1), whose data did not change.** With n = 147 the difference has a
  standard error of ≈5.2 points (−1.2σ), so it is consistent with run-to-run variance. This shows how large
  single-seed noise is at this scale.

### 7.3 Bits per byte of the base models (secondary metric)

2²¹ tokens per validation set:

| Validation set | A: baseline | B: dedup | Δ (B − A) |
|---|---|---|---|
| `fineweb_6` | 1.0415 | 1.0416 | +0.0000 |
| `finemath` | 0.7772 | 0.7773 | +0.0001 |
| `codeparrot` (original) | 0.5782 | 0.5795 | +0.0013 (+0.2%) |
| `codeparrot_dedup` | 0.5877 | 0.5941 | +0.0064 (+1.1%) |

**FineWeb and FineMath are unchanged**, as predicted: the shared part of the pretraining is unaffected by the
intervention.

**The code rows are confounded by train/validation overlap between the arms.** This is a design flaw of D8,
found after the run. The pipeline draws each source's validation split *after* filtering and shuffling, so the
two code sources split the same files differently. Checked by exact text hashes:
- 96.0% of the `codeparrot_dedup` val documents are in the **training** split of `codeparrot` (arm A's data);
- 87.4% of the `codeparrot` val documents are in the training split of `codeparrot_dedup` (arm B's data);
- only 80 documents are held out from both.

At proxy scale each arm reads only ~40% of its code training documents, so the exposure is partial, but the bias
is clear in direction:
- **`codeparrot_dedup` row:** biased in favour of A, so its +1.1% cannot be interpreted.
- **`codeparrot` row:** biased in favour of **B**. B is nevertheless slightly worse (+0.2%). This is weak
  evidence that deduplication did not make the model better at modelling ordinary CodeParrot code.

A clean comparison would use only the 80 documents held out from both arms, or a held-out set built before
filtering.

### 7.4 Decision

By the rule of §5, **|Δ| = 2.8 < 3: inconclusive. We keep the baseline without CodeParrot deduplication** for the
full-budget run. None of the measurements supports the hypothesis:
- the code subsets did not improve;
- the point estimate of the score is negative;
- the one bpb comparison whose bias favours dedup does not favour it.

A plausible explanation, for the report: at a 20% code share and 2,520 steps, each arm reads only ~0.4B of
~1.0–1.5B available code tokens, about 40% of the code documents. A boilerplate cluster of 1,000 copies is then
seen only ~400 times either way, and the removed files were mainly licence headers, generated configuration and
module templates. These are unlikely to matter for short functions such as MBPP's.

*Correction (2026-12-16; `mixture_study.md` §7.4; applies here and to "~40%" in §7.3):*
- **Share of code read:** arm A read 22% of CodeParrot's tokens and arm B 32% of the deduplicated source, not ~40%.
- **Code actually trained:** about 0.09B tokens per arm, because the loader discards most of each long code file.
- **Effect on the explanation:** this makes it *stronger*. A cluster of 1,000 copies is read only ~220 times in arm
  A, and mostly as cropped file openings, so the share of training affected by the removed duplicates is even
  smaller than assumed.

The repetition harms described by Hernandez et al. (2022) concern far larger fractions of the training tokens
being repeated, so in our setting they may simply be too small to measure. We report this as a negative result.

### 7.5 Side observation: proxy vs full budget

Arm A is the full-budget recipe with 2,520 instead of 7,000 pretraining steps (36.8% instead of 97.4% of B, no
RL). It reaches 22.3, against 23.2 for the full-budget model after SFT (`full_budget_baseline.md` §4). The
difference of 0.9 points is within noise, for 2.8× the pretraining compute. With the current SFT recipe, longer
pretraining on this mixture gave no measurable gain on the validation suite. This is relevant for the report's
discussion of compute allocation: it suggests that the remaining budget would be better spent on other levers
than on more of the same pretraining data.

*Scope (2026-12-16):* this holds for the baseline mixture only. For the math/code mixture M6, the same 2.8× more
pretraining gained +5.3 points (24.58 → 29.91, `mixture_study.md` §7.5). The saturation is a property of the
web-heavy mixture, not of d12 pretraining in general.

## Files

`my_filters.py`, `configs/data/dedup_code.json`, `configs/mixtures/dedup_code.json`, `scripts/base_bpb.py`,
`runs/dedup_code_experiment.sh`. The runner `runs/full_budget.sh` now reuses an existing tokenizer instead of
retraining it, so that the two concurrent jobs do not rewrite it while the other reads it (it is deterministic, and
a fresh `NANOCHAT_BASE_DIR` still trains it).
