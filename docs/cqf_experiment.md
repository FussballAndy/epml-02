# Experiment: classifier-based quality filtering (CQF) of FineWeb

This document records the design of the experiment and its decisions, for the report. §1–6 were written before any
result. Results are added in §7 when the runs have finished.

## 1. Questions

1. Does filtering the web half of the pretraining data with a quality classifier improve the model at equal compute?
2. How does this depend on the selection fraction k?
3. How much compute does the classifier need?

**Method** (Nait Saada et al., ICML 2026, see `docs/references.md`). Embed every document. Train an L2-regularized
logistic regression on n embeddings from a high-quality (HQ) set and n from the low-quality (LQ) set. Its
probability s(x) ∈ [0, 1] that x belongs to the HQ set is the quality score. Keep the top k of the LQ set. In the
paper, CQF improved downstream accuracy, mostly more so at smaller k, but a small k hurt when the HQ set was
mathematical web text (openwebmath), which the authors attribute to over-specialized documents.

**C_data is not part of B.** The budget of 3·10¹⁸ FLOPs covers pretraining, SFT and RL. The classifier's FLOPs are
declared (`data_flops`) but take nothing from the language model. Question 3 is therefore about the declared C_data
and GPU time, not about a trade-off inside B.

## 2. Design: one factor, equal compute

The recipe is that of the mixture study (`docs/mixture_study.md`): d8, 1,920 steps × 256 sequences, the same SFT (200
steps × 512), no RL, mixture 50% web / 30% FineMath / 20% CodeParrot, 6.1% of B per run. Only the web half changes.

| Run | Web half | Classifier |
|---|---|---|
| `d8_mix_A` (point A of the mixture study) | `fineweb_6`, unfiltered (k = 100%) | – |
| `d8_cqf_minilm256_k50` | top 50% | MiniLM, 256 tokens |
| `d8_cqf_minilm256_k25` | top 25% | MiniLM, 256 tokens |
| `d8_cqf_minilm256_k10` | top 10% | MiniLM, 256 tokens |
| `d8_cqf_hash_k25` | top 25% | hashed n-grams (almost free) |

**D1. HQ = FineMath + CodeParrot, half each; LQ = FineWeb.** The paper's HQ sets are not in the catalog. These two
cover both graded families and consist of whole documents, so the length bias that the paper reports for short HQ
texts is less of a risk. Only FineWeb is filtered. The SFT problem sets would be closer to the evaluation, but the
README restricts post-training datasets to SFT, and their texts are short.

**D2. k ≥ 10%, so that no source is repeated.** A d8 run reads ~0.39B document tokens of web text, and `fineweb_6` has
~4.2B. The paper also avoids repetition. The epoch counters in the logs verify it.

**D3. Classifier tiers.** All are compared offline on 200K documents; the LLM runs use `minilm256` and `hash`.

| Tier | Embedding | C_data for `fineweb_6` (estimate) |
|---|---|---|
| `hash` | hashed word 1-2-grams, 2¹⁸ features | ~5·10⁹ |
| `minilm64` | all-MiniLM-L6-v2 (sBert, p = 384), first 64 tokens | ~9·10¹⁵ (0.3% of B) |
| `minilm256` | the same, first 256 tokens (reference) | ~3·10¹⁶ (1%) |
| `mpnet256` | all-mpnet-base-v2 (p = 768), first 256 tokens | ~2.5·10¹⁷ (8%) |

**D4. Classifier training.** n = 20,000 documents per class. The L2 strength maximizes held-out accuracy, as in the
paper. The reported accuracy is measured on a third split. `analyze` also varies n from 1,000 to 30,000.

**D5. Ranking by the logit.** s(x) is a monotonic function of the logit, so the order is the same, but s(x) saturates
near 0 and 1 in floating point, which would create ties.

**D6. The validation documents of `fineweb_6` are excluded from every CQF source.** In the CodeParrot dedup
experiment, the validation sets overlapped with the other arm's training data (`dedup_code_experiment.md` §7.3). Here
`fineweb_6`, `finemath` and `codeparrot` val are held out from all runs, so their bpb can be compared.

## 3. Implementation

- **`scripts/cqf.py score`** scores all raw documents in GPU batches and writes one keep-mask per k. The filters
  `my_filters.py:cqf_*` look the decision up by document position, because the pipeline calls a filter on one document
  at a time. Every 1,000th document is hashed: a mask that belongs to other shards or another order stops the build.
- **Allowed by the rules:** the filter only selects whole catalog documents (README §8, rules 2 and 5). The encoders
  are open-weight models with pinned revisions, used only for selection.
- **Declared compute:** 2 × active parameters × tokens scored (README §8), with the classifier's training documents
  included. Each source declares a full scoring pass, although the three k of `minilm256` share one. The formula leaves
  out the attention products: the operations counted by torch are 1.03–1.11× the declared number
  (`python -m scripts.cqf check-flops`).
- **Reproducibility.** GPU rounding can flip documents at the threshold, which would change the fingerprint. To use a
  CQF source in a submission, commit its mask: copy `$NANOCHAT_BASE_DIR/cqf/<tier>/keep_k<k>.npz` to
  `configs/cqf/<tier>_k<k>.npz`, where the filter looks first. It is below 1 MB for 6 shards.
- **Dependencies:** `scikit-learn` and `transformers`. `transformers` is capped below 5.21 because that keeps `kernels`
  (Flash Attention) at the version of our earlier runs.

## 4. Metrics

1. **Primary:** the validation score after SFT.
2. **Secondary:** bpb of the base models on the fixed validation sets of `fineweb_6`, `finemath` and `codeparrot`. The
   last two are also the HQ sets, so they show whether CQF improves language modelling on HQ data. The paper found
   that it often does not. Our runs also train on these two sources directly, which dilutes the effect.
3. **Classifier (offline):** test accuracy, overlap of the selected documents between tiers and between values of n,
   and the rank correlation of the score with document length.

## 5. Decision rule (fixed before the results)

The standard error of a score difference is ≈1.6 points (`full_budget_baseline.md` §4).
- **Δ score ≥ +3 points over `d8_mix_A`:** CQF helps at d8. Run the best k once at d12 proxy scale (§6).
- **|Δ| < 3:** inconclusive. Report the bpb and the offline results as evidence. The d12 check is optional.
- **Δ ≤ −3:** CQF hurts in this setting; report as a negative result.
- **Classifier compute:** if `hash` and `minilm256` at k = 25% differ by less than 3 points, the result gives no reason to
  pay for the neural embedder.

The submission keeps the full-budget baseline in every case: no full-budget run fits before the deadline.
*(Superseded 2026-12-16: the submission is the full-budget M6 recipe (`runs/experiment.sh`, formerly `runs/final.sh`; `mixture_study.md` §7.5),
which uses no FineWeb. CQF of FineWeb therefore does not apply to it.)*

## 6. Running it

```bash
bash runs/cqf_experiment.sh              # everything: prep -> 4 d8 runs -> bpb and table (DRY_RUN=1 prints the jobs)
```

The prep job (`runs/cqf_prep.slurm`) writes `results/cqf_analysis.md`; the last job writes `results/cqf_report.md`.

The d12 check, submitted by hand after reading the report (compare with `d12_fb_proxy`, 22.3):

```bash
K=minilm256_k25
sbatch --job-name=cqf_d12 --time=05:00:00 --export=ALL,PT_ITERS=2520,RL_TOKENS=0,PACKAGE=0,TAG=d12_cqf_$K,DATA_CONFIG=configs/data/cqf.json,PT_MIXTURE=configs/mixtures/cqf_$K.json runs/full_budget.slurm
```

At d12 the run needs ~1.0B web tokens. k = 25% of `fineweb_6` is about that much; k = 10% would be read ~2.4 times.
*(Corrected with tokens read, `mixture_study.md` §7.4 and §7.2 here: the d12 proxy baseline read 1.32B FineWeb
tokens, and filtered sources are read ~10% more for the same training (measured at d8). So about 1.45B: k = 25%
(1.26B) would be read ~1.15 times, k = 10% (0.54B) ~2.7 times. The d12 check was not run, §7.3.)*

**Limitations**
- **One run per point.** Seed variance is not measured, and a small CQF effect may be invisible in the score.
- **Only half of the mixture is filtered,** and the other half is already the HQ data, which limits the possible gain.
- **"Quality" here means resemblance to math pages and Python code,** not quality in general.
- **k also changes the document length and topic distribution,** not only quality. `analyze` reports the length part.

## 7. Results

Jobs (account `brodner`, where the data was built):
- prep 5342778 (1 h 22 min);
- arms minilm256_k50 5342779, minilm256_k25 5342780, minilm256_k10 5342781, hash_k25 5342782 (34 min each);
- bpb and report 5342783.

The baseline `d8_mix_A` is reused from the mixture study (5340320). All jobs completed. Tables generated by the
pipeline: `results/cqf_analysis.md` (offline) and `results/cqf_report.md` (LLM runs).

### 7.1 LLM runs (d8, 6.1% of B each)

| Run | k | C_data | FineWeb tokens kept | arithmetic | gsm8k_easy | python_math | mbpp_easy | **Score** | **Δ** | bpb web | bpb math | bpb code |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d8_mix_A | 100% | 0 | all | 4.0 | 7.5 | 39.5 | 2.2 | 13.3 | – | 1.1509 | 0.8992 | 0.6979 |
| minilm256_k50 | 50% | 3.0·10¹⁶ | 2.37B | 1.5 | 14.3 | 40.0 | 2.2 | 14.5 | +1.2 | 1.1588 | 0.8953 | 0.6936 |
| minilm256_k25 | 25% | 3.0·10¹⁶ | 1.26B | 3.5 | 10.2 | 39.5 | 1.1 | 13.6 | +0.3 | 1.1713 | 0.8904 | 0.6888 |
| minilm256_k10 | 10% | 3.0·10¹⁶ | 0.54B | 3.5 | 14.3 | 44.5 | 1.1 | 15.8 | +2.6 | 1.1902 | 0.8848 | 0.6818 |
| hash_k25 | 25% | 4.6·10⁹ | 1.08B | 5.0 | 15.6 | 41.0 | 3.3 | 16.2 | +2.9 | 1.1769 | 0.8896 | 0.6881 |

**Score (Q1, Q2).** Every CQF arm scores at least as well as the unfiltered baseline (+0.3 to +2.9). No arm
reaches the +3 threshold (SE of a difference ≈ 1.6), so by the decision rule (§5) the result is **inconclusive**.
The score does not change monotonically with k: k = 25% gives +0.3, between k = 50% (+1.2) and k = 10% (+2.6). The
noise is as large as the differences between arms.

**Bpb (Q1, Q2) is monotonic in k, which the score is not.** The base models' bpb on the HQ validation sets falls
steadily as k shrinks:
- FineMath bpb: 0.8992 → 0.8953 → 0.8904 → 0.8848, down 1.6%;
- CodeParrot bpb: 0.6979 → 0.6936 → 0.6888 → 0.6818, down 2.3%;
- FineWeb bpb rises: 1.1509 → 1.1902, up 3.4%.

The classifier therefore does what it was trained to do: it moves the web half towards math and code. This is the
opposite of the paper's observation that CQF does not necessarily lower the loss on the HQ set. A plausible reason
is that our HQ sets are also in the training mixture and are what the validation measures, so resemblance to them
pays off directly.

**Classifier compute (Q3).** The almost free `hash` classifier at k = 25% (C_data 4.6·10⁹) scores 16.2, against 13.6
for `minilm256` at the same k (C_data 3.0·10¹⁶, 1% of B, not counted in B). That is a difference of 2.6 points, below
the threshold, so **the result gives no reason to pay for the neural embedder** (decision rule §5). Its bpb is the
same within 0.001–0.006. The offline analysis (`results/cqf_analysis.md`) agrees: `hash` reaches the highest test
accuracy (99.1% vs 98.1% for `minilm256`). Its top-25% selection overlaps only 42% with `minilm256`'s, and both
score about the same, so many different selections work equally well. `hash` has a mild negative correlation with
document length (Spearman −0.16), the neural tiers ≈ 0.

### 7.2 Caveats found in the results

- **k = 10% repeated slightly.** D2 assumed a d8 run reads ~0.39B web tokens. It actually reads ~0.51–0.56B
  (checkpoint loader state), because the mixture counts tokens *read*, cropped tails included (`mixture_study.md`
  §7.4). The k = 10% source (0.54B) started its 2nd epoch at step 1,876 of 1,920, so 2% of the run re-reads data.
  This is negligible here, but D2's estimate was low.
- **CQF also changes the trained composition.** The filtered web documents are cropped more: k = 10% reads 1.111B
  tokens for the same 0.503B trained, against 1.011B for the baseline. With the yields of `mixture_study.md` §7.4,
  the trained share of web text falls from about 66% (baseline) to about 63% (k = 10%), and math + code rises
  accordingly. Part of any CQF effect may be this small shift towards math and code, not quality as such.
- **The hash–minilm256 comparison at k = 25% is not purely about the classifier.** k selects 25% of the
  *documents*, but `hash` kept 1.08B tokens against 1.26B for `minilm256`. This is consistent with `hash`'s mild
  preference for shorter documents (Spearman −0.16 with length, §7.1). Shorter documents also change the packing:
  fewer tokens fall in cropped tails, so the web yield per token read, and with it the trained composition, differ
  slightly between the two arms. The 2.6-point difference is below the threshold anyway, but it mixes classifier
  quality with document length and packing yield.
- **Context from the mixture study.** Dropping web text entirely (M6, d8: 17.8) scores higher than every CQF arm
  (13.6–16.2). At d8, making web text more math-like helps less than replacing it with math and code. Our final
  recipe (M6) uses no web data, so CQF of FineWeb does not apply to it.

### 7.3 Conclusion

**Inconclusive on the score, clear on bpb.** CQF with an HQ set of FineMath + CodeParrot shifts FineWeb towards math
and code: HQ bpb falls monotonically with k. The score effect (+0.3 to +2.9) is positive in all four arms, but
below our detection threshold for single d8 runs. The cheap `hash` classifier is as good as the 6.5·10⁶ times more
expensive `minilm256`. The d12 check (§6) is optional under the rule, and we do not run it: the final recipe uses no
web data, and M6 beats every CQF arm at d8.

## Files

`scripts/cqf.py`, `my_filters.py`, `runs/cqf_prep.slurm`, `runs/cqf_experiment.sh`. Generated by the prep job:
`configs/data/cqf.json`, `configs/mixtures/cqf_*.json`.
