# Report requirements: tracking

A reviewer suggested tracking three report requirements from early on:
- **(a)** a decontamination analysis based on the manifests' `contaminated_removed`;
- **(b)** a log of the total exploration compute;
- **(c)** a discussion of the d12 vs d14/d16 trade-off.

This file collects the material for each and is updated after every run. Last update: 2026-12-16.

---

## (a) Decontamination analysis

**Method (course pipeline, `nanochat/datapipe.py`, not modifiable).** Every source is checked against the
validation suite (`data/val/code_val.jsonl`, `math_val.jsonl`). A document is removed if it shares a 13-word
n-gram with an evaluation item, or an 8-word n-gram for short items. Graders repeat the check against the hidden
test suite. The RL problems are additionally excluded by a fixed list (`nanochat/rl_exclude.json`).

**Our near-duplicate check on top** (`docs/contamination_check.md`, job 5342530):
- **Scope:** 2.5M documents (all SFT and RL sources, FineMath, CodeParrot), word 3-gram Jaccard similarity and
  containment against all 638 val problems.
- **Result:** **0 val problems with a near-duplicate** (Jaccard ≥ 0.7 or containment ≥ 0.9). The closest matches
  (containment 0.7–0.875) are MBPP sibling tasks and generic wording in FineMath pages, all checked by hand.
- **Caveat:** the arithmetic questions (5 words) are below the 8-gram minimum. Up to 44 of their 200 expressions
  occur inside SFT solutions; we report this as exposure to the fact, not as a copied item.

**Removed documents per source** (from the manifests in `$NANOCHAT_BASE_DIR/data/*/manifest.json`, identical to
`contaminated_removed` in the data card of the submitted model, `submission_final/data_card.json`, for the sources it
uses: no FineWeb, no `codeparrot_dedup`):

| Part | Source | Raw docs | Exact dups removed | Contaminated removed | Evaluation subsets hit |
|---|---|---|---|---|---|
| pretrain | `fineweb` (tokenizer only) | 4,188,430 | 4,070 | 0 | – |
| pretrain | `fineweb_6` | 6,275,704 | 9,303 | 0 | – |
| pretrain | `finemath` | 1,465,520 | 0 | **14** | arithmetic 8, mbpp_easy 3, gsm8k_easy 2, python_math 1 |
| pretrain | `codeparrot` | 477,028 | 4,750 | 0 | – |
| pretrain | `codeparrot_dedup` | 477,028 | 0 (104,560 filtered first) | 0 | – |
| sft | `gsm8k` | 7,473 | 0 | 0 | – |
| sft | `mbpp` | 474 | 0 | **5** | mbpp_easy 5 |
| sft | `metamathqa` | 240,000 | 6,291 | 0 | – |
| sft | `tinygsm_200k` | 696,830 | 17,197 | **1** | gsm8k_easy 1 |
| sft | `magicoder` | 38,284 | 0 | 0 | – |
| sft | `smoltalk` | 460,341 | 129 | **5** | mbpp_easy 5 |
| rl | `gsm8k` | 7,473 | 0 | 2 (fixed exclusion list) | – |
| rl | `mbpp` | 474 | 0 | 32 (fixed exclusion list) | – |
| rl | `tinygsm` | 696,830 | 17,197 | 55 (fixed exclusion list) | – |

**Observations for the report:**
- **Contamination is rare and concentrated in code.** 25 training documents were removed in total (14 + 11 in
  pretraining and SFT), against 8.2M pretraining and ~525K SFT documents.
- **MBPP's own non-test splits contained 5 problems of mbpp_easy (the MBPP test split).** Examples: "find the
  median of two sorted arrays of same size" (mbpp_easy/397) and "split a string at uppercase letters"
  (mbpp_easy/15). So "never the test split" does not mean "no test problems": MBPP has duplicate problems across
  splits. SmolTalk contained 5 further mbpp_easy tasks.
- **FineMath's 14 hits are mostly arithmetic items** (8): worksheet-like pages that contain the same short
  arithmetic questions.
- **CodeParrot and FineWeb had none,** at the n-gram level.

**Limitations:**
- **Paraphrases can slip through.** N-gram matching does not catch reworded problems, and MetaMathQA and TinyGSM
  consist largely of rewordings and LLM-generated problems. *Done (2026-12-15):* the near-duplicate check above
  (`docs/contamination_check.md`) found no near-copies at shingle level. Fully reworded (semantic) duplicates
  remain undetectable without an embedding model.
- **The hidden test suite is not checked by us.** Graders repeat decontamination against it.
- **Earlier builds were overwritten.** The manifests of the first runs' builds (4/5/4 shards) were replaced when
  sources were rebuilt. Each `submission_*/data_manifest.json` keeps the manifests of its own run.

---

## (b) Exploration compute log

Account `brodner` only. Teammates' runs must be added. Training FLOPs are from the checkpoints' compute ledgers
(as printed in the logs and `results/*.json`). Inference, evaluation and data preparation are not training FLOPs.

| Job | Run | Hardware | Wall time | C_pretrain | C_SFT | C_RL | Notes |
|---|---|---|---|---|---|---|---|
| 5248521 | smoke test | MIG 1g.12gb | 0:09 | 1.98·10¹³ (all stages) | | | tiny model |
| 5250943 | course baseline | L40S | 3:01 | 1.022·10¹⁸ | 3.45·10¹⁶ | 0 | score 6.7 |
| 5265486 | + math & code mixture | L40S | 2:44 | 1.022·10¹⁸ | 3.45·10¹⁶ | 0 | score 11.2 |
| 5279483 | math_code_long, failed | L40S | 0:51 | 0 | 0 | 0 | failed in the tokenizer check, before training |
| 5281319 | math_code_long | L40S | 9:30 | 2.840·10¹⁸ | 3.45·10¹⁶ | 0 | score 12.9 |
| 5284749 | full-budget prep (+ RL test) | MIG 2g.24gb | 0:07 | 0 | 0 | 1.12·10¹⁴ | |
| 5284770 | full-budget baseline | L40S | 0:57 | (reused from 5281319) | 8.11·10¹⁶ | 2.12·10¹⁶ | score 23.0 (23.2 after SFT) |
| 5313893 | near-dup analysis | L40S (CPU only) | 0:16 | 0 | 0 | 0 | MinHash, no model |
| 5322109 | bpb script test | MIG 2g.24gb | 0:00 | 0 | 0 | 0 | evaluation only |
| 5322118 | proxy baseline | L40S | 2:41 | 1.022·10¹⁸ | 8.11·10¹⁶ | 0 | score 22.3 |
| 5322122 | proxy CodeParrot dedup | L40S | 2:55 | 1.022·10¹⁸ | 8.11·10¹⁶ | 0 | score 19.5 |
| 5322123 | proxy bpb comparison | MIG 2g.24gb | 0:03 | 0 | 0 | 0 | evaluation only |
| 5341200 | code error analysis (re-eval of full-budget SFT/RL) | MIG 2g.24gb | 0:03 | 0 | 0 | 0 | evaluation only |
| 5341201, 5341202 | SFT code ablation, failed | L40S | 0:00 | 0 | 0 | 0 | wrong base tag, before training |
| 5341203 | RL math 2e7 + code 0 | L40S | 0:26 | (reused) | (reused) | 2.10·10¹⁶ | score 24.3 |
| 5341204 | RL math 1e7 + code 0 | L40S | 0:14 | (reused) | (reused) | 1.05·10¹⁶ | score 22.8 |
| 5341205 | code error analysis | MIG 2g.24gb | 0:01 | 0 | 0 | 0 | no model |
| 5341816 | SFT: Magicoder without truncated conversations | L40S | 0:14 | (reused) | 8.11·10¹⁶ | 0 | score 23.7 (SFT) |
| 5341817 | SFT: code-heavy mixture | L40S | 0:14 | (reused) | 8.11·10¹⁶ | 0 | score 21.3 (SFT) |
| 5341818 | code error analysis | MIG 2g.24gb | 0:01 | 0 | 0 | 0 | no model |
| 5340320–5340327 | d8 mixture study, 8 runs (A, M1–M7) | L40S | 8 × 0:34 = 4:31 | 8 × 1.520·10¹⁷ | 8 × 3.17·10¹⁶ | 0 | scores 13.3–17.8 |
| 5340328 | mixture analysis (bpb + fit) | MIG 2g.24gb | 0:05 | 0 | 0 | 0 | evaluation only |
| 5340329 | d12 transfer of M6 (0/50/50) | L40S | 2:41 | 1.022·10¹⁸ | 8.11·10¹⁶ | 0 | score 24.6 |
| 5342259, 5342287, 5342292 | Slurm mail tests | MIG 1g.12gb | 0:00 | 0 | 0 | 0 | `hostname` only |
| 5342530 | near-duplicate contamination check | L40S (CPU only) | 0:02 | 0 | 0 | 0 | no model; 0 near-duplicates |
| **5342463** | **final recipe = submitted model**: M6 full budget + math-only RL (`runs/experiment.sh`, then named `runs/final.sh`) | L40S | 7:23 | 2.840·10¹⁸ | 8.11·10¹⁶ | 2.09·10¹⁶ | **score 31.9; 2.942·10¹⁸ = 98.07% of B** |
| 5342778 | CQF prep: classifier comparison, scoring, filtered sources | L40S | 1:22 | 0 | 0 | 0 | C_data of the scoring, not training: minilm256 3.0·10¹⁶, hash 4.6·10⁹ (declared in configs/data/cqf.json; not in B) |
| 5342779–5342782 | CQF d8 runs, 4 arms | L40S | 4 × 0:34 = 2:16 | 4 × 1.520·10¹⁷ | 4 × 3.17·10¹⁶ | 0 | scores 13.6–16.2 |
| 5342783 | CQF bpb + report | MIG 2g.24gb | 0:03 | 0 | 0 | 0 | evaluation only |
| 5348556 | dry run of `submission_final` | MIG 2g.24gb | 0:01 | 0 | 0 | 0 | evaluation only: 31.82, within budget |
| 5350981 | re-evaluation of the final checkpoints (cancelled while queued, moved to MIG) | L40S | 0:00 | 0 | 0 | 0 | never started |
| 5351281 | re-evaluation of the final SFT and RL checkpoints with outputs | MIG 2g.24gb | 0:04 | 0 | 0 | 0 | evaluation only |
| **Total** | | | **L40S 42.4 h, MIG 0.6 h** | **1.262·10¹⁹** | **1.052·10¹⁸** | **7.37·10¹⁶** | **1.374·10¹⁹ = 4.58 B** |

Of this total, 2.94·10¹⁸ is the submitted model's own lineage (job 5342463). The other 1.08·10¹⁹ = 3.60 B is
exploration. The CQF scoring compute (C_data 3.0·10¹⁶) is declared separately and is not in this table.

- **The submitted model's own lineage is 2.942·10¹⁸ (98.07% of B)**, all from job 5342463: pretraining 2.840·10¹⁸,
  SFT 8.11·10¹⁶, RL 2.09·10¹⁶. (Before 2026-12-16 the candidate was the baseline lineage, whose pretraining was
  reused from job 5281319.) Exploration compute does not count toward B (project description, App. C), but the
  report must state it.
- **Declared C_data is 0 for every source in the submitted model's lineage** (all 9 sources in
  `submission_final/data_card.json`): no model was used to select its data. Exploratory sources outside the
  submission are declared separately. The CQF sources declare non-zero C_data (job 5342778 above,
  `configs/data/cqf.json`). `codeparrot_dedup` declares 0 because MinHash uses no model FLOPs.
- **How to update:** append a row per job. FLOPs come from the job log
  (`grep -E "C_(pretrain|SFT|RL)" slurm_logs/<job>.out`) and wall time from `sacct -j <job> -X -o Elapsed`.
  Count pretraining that is reused (`SKIP_PRETRAIN=1`) only once.

---

## (c) d12 vs d14/d16: compute trade-off

**Our decision so far:** d12 throughout. The data direction of the project description asks to keep model and
schedule fixed, so that data effects are not confounded with scale (full-budget baseline, D1). The rubric (C)
nevertheless asks for a discussion of the model size vs data trade-off.

**Analytical comparison at full budget** (`python -m scripts.plan_budget --sweep 8,10,12,14,16,20 --sft-steps 200
--rl-math-tokens 1e7 --rl-code-tokens 1e7`; each model pretrains on all budget left after SFT and RL):

| Model | Width | Scaling params | FLOPs/token | Pretraining tokens | Tokens/param | SFT (200 steps) | RL (1e7+1e7) |
|---|---|---|---|---|---|---|---|
| d10 | 640 | 70M | 5.0·10⁸ | 5.9B | 84 | | |
| **d12** (ours) | 768 | 110M | 7.7·10⁸ | 3.7B | **34** | 2.7% of B | 0.7% |
| d14 | 896 | 164M | 1.14·10⁹ | 2.5B | **15** | 4.0% | 1.0% |
| d16 | 1,024 | 235M | 1.61·10⁹ | 1.7B | **7.4** | 5.6% | 1.5% |

d14 at full budget: `base_train --depth 14 --num-iterations 4769`. d16: `--num-iterations 3301`. Both fill 100% of
B; leave a margin as in our baseline.

**Arguments for discussion:**
1. **Scaling-law view.** nanochat's tuned ratio is ~12 tokens per parameter (Chinchilla: ~20). At full budget,
   d12 trains at 34 tokens/param, i.e. *beyond* compute-optimal, and d14 (15) is closest to it. For pretraining
   loss alone, the budget is better spent on d14 than on more d12 tokens; d16 (7.4) would be under-trained.
2. **Our own evidence depends on the mixture.**
   - *Baseline mixture (50/30/20):* extending d12 pretraining from 12 to 34 tokens/param improved bpb (0.422 →
     0.399, course SFT) but not the validation score (22.3 → 23.2 with our SFT, within noise; baseline doc §4).
     That looks like diminishing returns beyond the compute-optimal ratio.
   - *Math/code mixture M6 (2026-12-16):* the same extension gained **+5.3 points** (24.58 → 29.91 after SFT,
     `mixture_study.md` §7.5). For the mixture we submit, extra d12 tokens are clearly *not* saturated.

   This weakens the case for d14: the score kept rising with more d12 tokens. Whether d14 would rise further is
   untested.
3. **Against larger models:**
   - **Post-training gets more expensive.** SFT and RL cost per token scales with model size, so the same SFT
     costs 4.0% of B at d14 and 5.6% at d16, instead of 2.7%. Our largest gain came from SFT data (+10 points).
   - **Pretraining tokens fall** from 3.7B to 2.5B (d14) or 1.7B (d16).
   - **Interaction with the data study** (recomputed 2026-12-16 from the yields of `mixture_study.md` §7.4: CodeParrot
     0.176, FineMath 0.446, FineWeb ≈ 0.66; tokens per epoch: CodeParrot 2.37B, deduplicated 1.65B, FineMath 2.44B).
     With fewer pretraining tokens, each source is read less:
     - **M6, the submitted mixture:** d12 reads 5.90B tokens per source (about 2.5 epochs of CodeParrot and
       FineMath). d14 would read 2.5B / 0.622 = 4.0B per source, about 1.7 epochs. Less repetition, but the M6
       result shows that 2.5 epochs did not prevent a large gain.
     - **Baseline mixture with deduplicated CodeParrot:** read 0.89 times at d12 and about 0.61 times at d14. An
       earlier version of this point claimed a repetition problem at d12 that only d14 would remove. With the
       measured sizes there is none at either depth.

     *(The first version of this point used token estimates from before §7.4 and is replaced.)*
4. **Inference is not budgeted.** A larger model's greedy decoding costs nothing in B, which favours larger models
   for the score.

**Evidence still missing:** no d14 or d16 run exists. A proxy-scale comparison would be misleading: at 36.8% of B,
d14 gets only ~5.6 tokens/param, so the comparison would favour the smaller model by construction. A meaningful
test is one full-budget d14 run (~9 h on one L40S, same data and SFT recipe as the full-budget baseline) against
the existing d12 result (23.2 after SFT, 23.0 after RL). Given the deadline (Dec 17) and the queue, this is a
decision for the team. Without it, (c) stays an analytical discussion supported by points 1–2.
*(2026-12-16: no d14 run was made. The d12 reference is now the submitted M6 recipe, 29.91 after SFT and 31.93
after RL; a d14 test would have to use that recipe.)*
