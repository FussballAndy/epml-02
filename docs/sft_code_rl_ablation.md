# Experiment: code in SFT and RL (mbpp_easy error analysis, SFT code ablation, math-only RL)

This document records the design of the experiment and its decisions, for the report. It answers a reviewer comment:
*"Do a quick mbpp_easy error analysis and consider an SFT code ablation (untruncated magicoder / higher general-Python
share) + checking --code-tokens 0 in RL."* Sections 1–6 were written before any result was known. Results go in §7.

## 1. Starting point: what we already know

Full-budget baseline (`docs/full_budget_baseline.md`), official solver (greedy, one sample, 512 new tokens):

| subset | n | SFT | after RL (1e7 math + 1e7 code tokens) |
|---|---|---|---|
| code/mbpp_easy | 91 | 4.4% (4) | **1.1% (1)** |
| code/python_math | 200 | 51.0% | 49.5% |
| math/arithmetic | 200 | 10.0% | 12.0% |
| math/gsm8k_easy | 147 | 27.2% | 29.3% |
| final score | 638 | 23.15 | 23.0 |

**How much each subset is worth.** The final score is the mean of the math and code family scores, and each family
score is the mean of its two subsets (check: code (4.40 + 51.0)/2 = 27.7, final (27.7 + 18.6)/2 = 23.15). So every
subset is 25% of the final score, whatever its size:
- one mbpp_easy problem is worth 25/91 = 0.27 points;
- one gsm8k_easy problem 0.17 points;
- one python_math or arithmetic problem 0.125 points.

mbpp_easy is almost all lost, so it has the most room to grow: +10 problems would add +2.7 points. *(Corrected after
the runs: this paragraph first assumed per-problem averaging. That changes no decision below, because the decision
rules use final scores.)*

**RL reward trajectory** (from the baseline log, `slurm_logs/full_budget-5284770.out`, mean reward per step,
averaged over fifths of training):

| domain | steps | 1st | 2nd | 3rd | 4th | 5th |
|---|---|---|---|---|---|---|
| math (GSM8K) | 208 | 0.47 | 0.56 | 0.59 | 0.59 | 0.53 |
| code (TinyGSM + MBPP) | 196 | 0.38 | 0.47 | 0.46 | **0.28** | **0.24** |

The code reward first rises and then falls to below its starting value. Math reward rises and stays up. The code
problems alternate between TinyGSM (50K problems) and MBPP (420 problems). The 196 code steps draw 8 MBPP problems
each, about 1,570 draws, so the RL run sees each MBPP train problem about 3.7 times. A falling reward on on-policy
training data is a sign of instability, not of overfitting. Possible causes are a policy collapse such as degenerate
or very long programs, or the no-KL REINFORCE update (`nanochat/rl.py`) on very sparse MBPP rewards. The RL pipeline
is fixed, so the only lever we have is the domain budget (`--math-tokens`, `--code-tokens`).

**Magicoder truncation.** `chat_sft` truncates every conversation to `max_seq_len + 1` = 1,025 tokens, the d12
context. `scripts/sft_token_stats.py` showed that 3,756 of 37,784 Magicoder conversations (9.9%) are longer. These
are trained on as a prefix: an answer cut off mid-program that never reaches `<|assistant_end|>`. They are 15% of
Magicoder's tokens. This may teach the model to write long, unfinished programs. The official solver stops at 512 new
tokens, and an unfinished program scores 0.

## 2. Questions and hypotheses

- **Q1, error analysis.** Why does the model fail mbpp_easy? Possible failure modes: no code, cut off at 512
  tokens, syntax error, wrong function name, runtime error, timeout, or wrong answer. Does RL change the mix?
- **H2a, untruncated Magicoder.** Training only on complete Magicoder answers, at the same token share, improves
  mbpp_easy. Mechanism: fewer cut-off answers and fewer `truncated` / `syntax` failures.
- **H2b, more general Python.** Raising the general-Python share of SFT from 17% to about 39% improves mbpp_easy.
  It may cost math, because MetaMathQA and SmolTalk shrink. The net effect on the final score is the question.
- **H3, math-only RL.** Code RL hurts mbpp_easy (4 → 1 solved) and does not help python_math (51 → 49.5). Spending the
  RL budget on math only (`--code-tokens 0`) keeps the SFT code score and gains more math.

## 3. Design

Every variant starts from the same pretrained checkpoint (C_pretrain = 2.840·10¹⁸) and changes one stage. That
checkpoint is `base:d12_math_code_long`: the full-budget SFT model was trained from it (same data, 7,000 steps), and no
base checkpoint is tagged `d12_full_budget`. Runner: `runs/sft_code_ablation.sh`. Submission: `runs/sft_code_ablation_submit.sh`.

| | changes | SFT mixture / RL budget | compute of the changed stage |
|---|---|---|---|
| **B** (baseline) | none | `gsm8k:4, metamathqa:0.82, mbpp:8, tinygsm_200k:0.6, magicoder:0.7, smoltalk:0.33`; RL 1e7 + 1e7 | SFT 8.11·10¹⁶, RL 2.12·10¹⁶ |
| **S1** magfit | SFT | `magicoder` 0.7 → **`magicoder_fit` 0.82** (same tokens, no truncated answers) | SFT 8.11·10¹⁶ |
| **S2** codeheavy | SFT | **`magicoder_fit` 2**, `metamathqa` 0.82 → **0.6**, `smoltalk` 0.33 → **0.1** | SFT 8.11·10¹⁶ |
| **R1** math 2e7 | RL | from `sft:d12_full_budget`: **math 2e7 + code 0** tokens | ≈ RL of B |
| **R2** math 1e7 | RL | from `sft:d12_full_budget`: **math 1e7 + code 0** tokens (`--code-tokens 0` literally) | ≈ ½ RL of B |

SFT token composition (before the 200-step cap reads ~103M tokens of it; the cap reads a proportional random subset,
because the mixture is globally shuffled):

| | math (GSM8K + MetaMathQA) | python_math (TinyGSM) | general Python (Magicoder + MBPP) | chat (SmolTalk) | total |
|---|---|---|---|---|---|
| B | 48.5M (45%) | 29.1M (27%) | 18.6M (17%) | 10.9M (10%) | 107M |
| S1 | 48.5M (45%) | 29.1M (27%) | 18.5M (17%) | 10.9M (10%) | 107M |
| S2 | 36.8M (32%) | 29.1M (26%) | 44.4M (39%) | 3.3M (3%) | 114M |

**D1. "Untruncated" means filtering out the long conversations, not training them at a longer context.** Training SFT
at 2,048 tokens would change the compute per step. It would also train positions that pretraining never saw (it ran
at 1,024), so two factors would change at once. Filtering is a pure data change. `my_filters:fits_sft_row` keeps a
conversation only if it renders, exactly as `chat_sft` renders it, to fewer than 1,025 tokens. Result: source
`magicoder_fit`, 33,981 train conversations, 21.9M tokens, 0 truncated (`configs/data/sft_code.json`). It is a
selection filter with no model, so `data_flops` = 0.

**D2. S1 keeps Magicoder's token share (0.82 × 21.9M ≈ 0.7 × 25.8M ≈ 18M).** Then S1 differs from B only in
*which* Magicoder conversations are read. S2 then tests the share separately.

**D3. S2 takes the extra Python tokens from MetaMathQA and SmolTalk, not from TinyGSM.** python_math is half of the
code family and is already at 51%. TinyGSM is the matching SFT data, so we keep it. MetaMathQA and SmolTalk are the
largest sources whose val subsets are not code. Magicoder at weight 2 is read about 1.8 times after the cap. A few
epochs of repetition is benign at this scale (Muennighoff et al. 2023).

**D4. Fixed SFT compute.** All variants train for exactly 200 steps of 524,288 tokens. A mixture changes *what* is
read, never how much.

**D5. Two RL variants.** R1 tests the reallocation at equal RL tokens. R2 is the literal `--code-tokens 0`: B with
its code half removed. If R2 ≈ B, the code half of RL is wasted compute. If R2 ≈ R1, more math RL does not help
either.

**D6. SFT variants are compared at the SFT stage.** The SFT ablations run without RL, so the RL effect (§1: about
±0 net) does not add variance. B's reference is `results/d12_full_budget_sft.json` (23.15). Combining the winning
SFT mixture with the winning RL budget is a follow-up, if time allows.

**D7. Per-problem outputs are saved for every run** (`evaluate.py --save-outputs`, `results/outputs/`). B's SFT and
RL outputs are regenerated once. Greedy decoding makes that identical to the original evaluation, and the job writes
`results/outputs/d12_full_budget_*_reeval.json` to check it.

## 4. Error-analysis method (Q1)

`scripts/code_error_analysis.py` re-executes every failing program in the official sandbox (same timeout and memory
limit as `tasks/eval_suite.py`). It assigns each failure the first matching category:

1. `empty`: no code extracted.
2. `truncated`: the generation hit the 512-token cap.
3. `syntax`: the program does not compile.
4. `wrong_name`: the required function (`entry_point` for MBPP, `solution` for python_math) is never defined.
5. `runtime`: an exception other than AssertionError.
6. `timeout`: the program ran out of time.
7. `wrong_answer`: the program runs, but an assert fails.

The script also counts programs that pass the *visible* test but fail the hidden ones, programs that call `input()`,
and programs that define a class, and reports program length. It was checked on synthetic programs: one per
category, each classified correctly.

## 5. Decision rules

The score SE is about 1.1 points, and the SE of a difference is about 1.6 (`docs/full_budget_baseline.md`). One
mbpp_easy problem is 0.27 points, so mbpp_easy alone is noisy: ±2 problems is noise. Because every variant is
evaluated on the same problems, we also compare **paired**: an exact McNemar test on the problems that one model
solves and the other does not, per subset.

- **S1 / S2.** Adopt the SFT mixture if its final score is ≥ B + 1.6 and no family drops by more than 3 points.
  Otherwise keep B. If mbpp_easy improves significantly (McNemar p < 0.05) but the final score does not, report it
  as a finding, but do not adopt the mixture.
- **R1 / R2.** Adopt `--code-tokens 0` if the variant's final score is ≥ B's RL score (23.0). If the scores are
  within 1.6, prefer the cheaper variant (R2 saves about 1·10¹⁶ FLOPs, 0.35% of B). This follows our rule from the
  pretraining-length finding: same score at lower cost.
- **Predictions.** Q1: mostly `wrong_answer` and `wrong_name`, and RL adds `truncated` or `syntax` failures, as the
  reward collapse suggests. H2a: a small effect, within noise. H2b: mbpp_easy up, math down, final score about the
  same. H3: R1 and R2 ≥ B, and mbpp_easy back at its SFT level.

## 6. Limitations

- One seed per variant. The SFT data order differs between mixtures, which itself adds noise of about the SE.
- mbpp_easy has 91 problems, so only large effects (≳ 6–8 problems) can be detected.
- The SFT and RL variants are tested separately (D6), so interactions between them are not measured.
- S2 changes three weights at once. It tests "more general Python" as a package, not each weight.

## 7. Results

Jobs: 5341200 and 5341205 (error analysis), 5341203 (R1), 5341204 (R2). S1 and S2 first failed (5341201, 5341202):
the runner loaded `base:d12_full_budget`, which does not exist. The full-budget SFT model was trained from
`base:d12_math_code_long`, which has the same data and 7,000 steps. They were resubmitted with that base (5341816,
5341817; analysis 5341818). Data: `results/code_error_analysis.json`, `results/outputs/*.jsonl`,
`results/d12_rl_math{2e7,1e7}_rl.json`.

### 7.1 Evaluation is not bit-reproducible across GPUs

The SFT and RL models of B were re-evaluated on a MIG slice (D7) and compared with the original L40S evaluation:

| model | L40S (original) | MIG re-evaluation | Δ |
|---|---|---|---|
| sft:d12_full_budget | 23.15 (mbpp 4.4, py_math 51.0, arith 10.0, gsm8k 27.2) | 23.83 (4.4, 51.5, 9.5, 29.9) | +0.68 |
| rl:d12_full_budget | 22.96 (1.1, 49.5, 12.0, 29.3) | 22.87 (1.1, 50.5, 12.0, 27.9) | −0.09 |

Greedy decoding is deterministic only for fixed numerics. A different GPU and a different batch composition give
slightly different bf16 logits, which flip near-ties between tokens. **This alone moves the final score by up to about
0.7 points.** It sets a floor under the noise of every comparison in our study: half the SE of a difference (1.6), on
top of training noise. Consequences:
- The D7 assumption ("identical to the original") was wrong. The error analysis of B therefore uses the MIG outputs.
  Its category counts describe the same models, but a few individual problems differ from the L40S run.
- Every *score* comparison below uses L40S evaluations only. The paired tests in §7.3 compare the MIG outputs of B
  with the L40S outputs of R1 and R2, so some discordant pairs there are hardware noise and the tests are
  conservative.

### 7.2 Q1: why mbpp_easy fails

Failure categories on mbpp_easy (n = 91; `scripts/code_error_analysis.py`):

| category | SFT (B) | RL (B: math + code) | R1: math 2e7 | R2: math 1e7 |
|---|---|---|---|---|
| correct | 4 | 1 | 1 | 1 |
| truncated (512-token cap) | 13 | 8 | 23 | 19 |
| syntax | 8 | **48** | 21 | 13 |
| wrong function name | 1 | 1 | 1 | 1 |
| runtime error | 31 (TypeError 19, NameError 6) | 17 | 27 | 32 |
| wrong answer | 34 | 16 | 18 | 25 |
| passes the visible test, fails hidden | 3 | 0 | 0 | 3 |
| contains U+FFFD (broken byte tokens) | 0 | 8 | 1 | 0 |

python_math failures are almost all `wrong_answer` (46% SFT, 47.5% RL), with ≤ 2% truncated and no syntax errors in
any model. That subset is limited by reasoning, not by the format.

**Findings:**
1. **The SFT model writes the right *format* but the wrong program.** It has the correct function name in 90/91 cases,
   no empty answers and few syntax errors. Most failures are semantic: wrong answers (37%) and runtime errors (34%,
   mostly TypeErrors from mixing up types, e.g. `len(d)` on an int). This is a capability limit of a 110M-parameter
   model, not a data-format problem that SFT data could fix cheaply.
2. **Truncation is a degenerate repetition loop, not a long correct program.** All `truncated` programs we inspected
   repeat a pattern until the 512-token cap, e.g. `if (n == 11): return (n % 10)` for every n, or `assert` followed
   by hundreds of spaces. This is typical of small greedy decoders. It costs 14% of mbpp_easy after SFT and grows
   with math-only RL (21–25%).
3. **Code RL breaks the model's code output.** After B's RL, 53% of mbpp_easy programs are syntax errors, versus 9%
   after SFT. They are not near misses but word salad inside a function skeleton, e.g.
   `def count_odd(nums):\n  count = lamb(list(), nightWriteWrite= Morris memory Brighton Brighton)` or `try multip
   forefront hazardous haw haw college haw architect Mart Mart`. Some contain stray tool-call tokens
   (`<|python_start|>`) and U+FFFD bytes. This matches the reward collapse in §1 (code reward 0.47 → 0.24). The
   no-KL REINFORCE update drifts the policy on code prompts. python_math survives, most likely because TinyGSM-style
   prompts are plentiful in SFT (about 120K conversations) and in RL (50K problems). MBPP-style prompts are rare:
   446 problems (repeated 8× in SFT) and 420 RL problems. This explanation is our interpretation; we did not test it.
4. **The mbpp_easy drop from 4 to 1 is NOT caused by code RL alone.** Math-only RL (R1, R2) also ends at 1/91. The
   failures move from syntax to truncation and runtime errors, but the solved count is the same. With n = 91 the
   change from 4 to 1 is not significant (§7.3: +1/−4, McNemar p = 0.375), so it is no evidence of harm by itself.
   The qualitative evidence of collapse (finding 3) is clear, but it affects problems the SFT model got wrong
   anyway.

### 7.3 H3: math-only RL (`--code-tokens 0`)

| | RL tokens (math + code) | C_RL | mbpp_easy | python_math | arithmetic | gsm8k_easy | **final** |
|---|---|---|---|---|---|---|---|
| SFT (no RL) | — | 0 | 4.4 | 51.0 | 10.0 | 27.2 | 23.15 |
| B | 1e7 + 1e7 | 2.12·10¹⁶ | 1.1 | 49.5 | 12.0 | 29.3 | 22.96 |
| **R1** | **2e7 + 0** | 2.10·10¹⁶ | 1.1 | 52.5 | 11.5 | 32.0 | **24.27** |
| R2 | 1e7 + 0 | 1.05·10¹⁶ | 1.1 | 49.5 | 10.0 | 30.6 | 22.80 |

All scores are L40S evaluations. Paired per-problem changes (solved by the second model only / by the first only,
exact McNemar test over all 638 problems):

| comparison | gained | lost | p |
|---|---|---|---|
| SFT → B | 49 | 52 | 0.84 |
| SFT → R1 | 51 | 45 | 0.61 |
| B → R1 | 55 | 46 | 0.43 |
| B → R2 | 49 | 51 | 0.92 |
| R2 → R1 | 44 | 33 | 0.25 |

**Reading.** R1 is the best RL variant: +1.3 over B, +1.1 over SFT. On the paired test, no RL variant differs
significantly from SFT or from the others. About 100 problems flip between any two models, in both directions. RL at
this budget (0.7% of B) mostly *reshuffles* which problems are solved, and the net effect is within noise. R1's gain
comes from gsm8k_easy (+2.7 vs B) and python_math (+3.0 vs B). Math-only RL keeps python_math, so code RL was not
needed to maintain it.

**Decision (by the rule in §5).** R1 (24.27) is ≥ B's RL score (22.96), so **we adopt `--code-tokens 0` with the
math budget doubled (`--math-tokens 2e7`)**. R2 is 0.16 below B and so fails the first condition, although by far
less than the noise. The cheaper-variant tie-break does not apply. Caveats for the report:
- The score gain itself is not significant: 1.3 < 1.6, p = 0.43.
- The decision rests on the score gain plus the mechanistic evidence that code RL damages the code output of this
  model (§7.2, finding 3) without improving python_math.
- RL compute is unchanged (2.10 vs 2.12·10¹⁶), so the choice costs nothing.

**Prediction check.** H3 is partly confirmed (R1 ≥ B), but mbpp_easy did *not* return to its SFT level. The Q1
prediction was wrong: the dominant failures are `wrong_answer` and `runtime`, not `wrong_name`. RL adds `syntax`
(code RL) or `truncated` (math RL) failures, as predicted.

### 7.4 H2a / H2b: SFT code ablation

Jobs 5341816 (S1) and 5341817 (S2): 200 SFT steps each, 8.114·10¹⁶ FLOPs (identical to B). Each was evaluated on an
L40S, like B's original evaluation. Final training losses: B 0.368, S1 0.354, S2 0.270. S2's loss is lower because
code is easier to predict; losses from different mixtures are not comparable.

| | mbpp_easy | python_math | arithmetic | gsm8k_easy | code family | math family | **final** |
|---|---|---|---|---|---|---|---|
| B | 4.4 (4) | 51.0 | 10.0 | 27.2 | 27.7 | 18.6 | 23.15 |
| S1 magfit | 2.2 (2) | 56.5 | 7.5 | 28.6 | 29.3 | 18.0 | 23.69 |
| S2 codeheavy | 3.3 (3) | 55.0 | 5.0 | 21.8 | 29.1 | **13.4** | **21.27** |

Paired per-problem changes (exact McNemar). B uses its MIG re-evaluation outputs (§7.1), so these tests are
conservative:

| comparison | mbpp_easy | python_math | arithmetic | gsm8k_easy | all |
|---|---|---|---|---|---|
| B → S1 | +1 / −3 (p 0.63) | +24 / −14 (0.14) | +9 / −13 (0.52) | +15 / −17 (0.86) | +49 / −47 (0.92) |
| B → S2 | +2 / −3 (1.00) | +25 / −18 (0.36) | +3 / −12 (**0.035**) | +8 / −20 (**0.036**) | +38 / −53 (0.14) |

Failure categories on mbpp_easy (n = 91):

| | correct | truncated | syntax | wrong name | runtime | wrong answer |
|---|---|---|---|---|---|---|
| B | 4 | 13 | 8 | 1 | 31 | 34 |
| S1 | 2 | 15 | 4 | 2 | 33 | 34 |
| S2 | 3 | 8 | 5 | 3 | 38 | 34 |

**H2a (untruncated Magicoder): not supported.** S1 is +0.5 over B, far below the 1.6 adoption threshold. mbpp_easy
does not move: 2 vs 4 solved, p = 0.63. The mechanism is also refuted: S1 has as many cut-off repetition loops as B
(15 vs 13). The repetition loops on mbpp_easy (§7.2, finding 2) are therefore *not* learned from the truncated
Magicoder answers. They are a property of greedy decoding in a small model. S1's python_math is +5.5 (p = 0.14). That
is not significant, and nothing in S1's change targets python_math, so we read it as noise and not as an effect.
**Decision: keep B's mixture.** `magicoder_fit` is the cleaner source, but it is not measurably better.

**H2b (more general Python): rejected.** Raising general Python from 17% to 39% of the SFT tokens does not improve
mbpp_easy: 3 vs 4 solved. More failures move from `truncated` to `runtime`; the model ends programs more often, but
they are still wrong. python_math is +4.0 (n.s.). The cost lands in math: −5.2 points in the math family, with
arithmetic and gsm8k_easy each significantly worse (p ≈ 0.035). The final score falls 1.9 points. It also fails the
"no family drops by more than 3 points" rule. **Decision: rejected.**

### 7.5 Conclusions

1. **mbpp_easy is capability-bound at d12, not data-format-bound.** Across five post-training variants (B's SFT,
   S1, S2, and three RL variants), mbpp_easy stays at 1–4 of 91 problems. The failures are semantic (wrong answers,
   type errors). Neither cleaner nor 2.3× more general-Python SFT data changes this. Where it can be improved, it must
   come from pretraining (the code share of the mixture study, `docs/mixture_study.md`) or a larger model, not from
   SFT.
2. **The SFT mixture of the baseline stays.** Neither code variant passes the adoption rule. Moving SFT tokens from
   math to code costs math significantly and does not buy code.
3. **RL: math only (`--math-tokens 2e7 --code-tokens 0`) is adopted** (§7.3). It has the best final score (24.27) at
   unchanged RL compute, and code RL demonstrably degrades code output (word salad, reward collapse). The score gain
   is within noise.
4. **Noise.** Two hardware platforms give up to 0.7 points of difference for the same model (§7.1). About 50 problems
   flip in each direction between any two post-training variants. Single-run differences below ~1.5 points are not
   interpretable in this study.

Compute of this experiment: SFT 2 × 8.11·10¹⁶ and RL 3.15·10¹⁶ = 1.94·10¹⁷ (0.065 B), about 1.4 L40S-hours.
