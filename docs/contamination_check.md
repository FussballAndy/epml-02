# Near-duplicate contamination check against the validation suite

This document records the design of the check, for report requirement (a) (`report_requirements.md`). Sections 1–5
were written before the results. Results go in §6.

## 1. Question

The pipeline removes a training document if it shares an exact word 13-gram (pretraining) or 8-gram (SFT) with a
validation problem (`nanochat/datapipe.py`; counts in the manifests, `report_requirements.md` (a)). That catches
verbatim copies. It misses:
- **paraphrases and number changes:** MetaMathQA rewrites problems, and TinyGSM generates GSM8K-style problems with an
  LLM, so a val problem may appear with changed wording or numbers;
- **short problems:** math/arithmetic questions ("What is 90 times 37?") have 5 words, fewer than the 8-gram
  minimum, so the exact check can never match them;
- **sibling problems:** for MBPP the same task can be worded slightly differently.

**Question:** how many val problems have a near-duplicate in our training data that the exact check let through?

## 2. Method (`scripts/contamination_check.py`)

**C1. Near-duplicate questions.**
- **Shingles:** word 3-grams of lowercased `\w+` tokens, numbers kept. The near-dedup analysis used 5-grams, for
  long documents. Val problems are 10–60 words, and 3-grams keep enough shingles per problem to resolve a paraphrase.
- **Text compared:** the user turn(s) of every SFT and RL conversation, against the val problem's text (`prompt`,
  else `question`). The instruction line shared by every TinyGSM and python_math problem ("Write a Python function
  `solution()` ...") is removed first; it would otherwise inflate every similarity.
- **Scores:**
  - exact **Jaccard similarity** of the two shingle sets (similar texts of similar length);
  - **containment:** the share of the val problem's shingles found in the training text. This catches a val
    problem embedded in a longer text.
- **Implementation:** an inverted index of the val shingles, so every training text is compared with all 638 val
  problems exactly. MinHash, as in our near-dedup analysis, is an approximation for *large* reference sets; with 638
  references the exact computation is cheap, so we use it.

**C2. Arithmetic expressions.** Each arithmetic val problem asks for "A op B". We search every training text, all
turns including answers, for that expression in words or symbols ("90 times 37", "90 * 37", "90 x 37"; also
"37 * 90" for + and ×). A hit means the model has *seen the fact* in training, not that the problem was copied.
Small products are common in GSM8K-style solutions, so some hits are expected and are reported as exposure.

**C3. Pretraining** (FineMath, CodeParrot): C1 by containment only, because a val problem inside a long web page or
file has a tiny Jaccard similarity. FineWeb is not checked: the final recipe does not use it, and it is the least
likely source of math/code val problems. The pipeline's exact n-gram check (`nanochat/datapipe.py`) found 0
contaminated documents in both FineWeb builds: `fineweb` (4 shards, tokenizer only) and `fineweb_6` (pretraining
of the baseline recipe; manifests, `report_requirements.md` (a)).

**Sources:**
- SFT: gsm8k, mbpp, smoltalk, tinygsm_200k, metamathqa, magicoder (`magicoder_fit` is a subset of magicoder);
- RL: gsm8k, tinygsm, mbpp (fixed by the course; reported, not changeable);
- pretraining: finemath, codeparrot.

## 3. Levels and decision rule

- Reported levels: Jaccard ≥ 0.5 / 0.7 / 0.9 and containment ≥ 0.7 / 0.9 / 1.0. Each is reported as training
  documents above the level and as val problems with a match above it.
- **Flagged** = Jaccard ≥ 0.7 or containment ≥ 0.9. This was calibrated on a test run over MBPP and GSM8K before the
  full check: MBPP sibling tasks ("find the first digit **in factorial** of a number" vs "find the first digit of a
  number") reach containment 0.80–0.82 and Jaccard ≤ 0.36. They are different problems, so 0.7 containment alone
  is too low a bar.
- Every flagged pair is inspected by hand (top 15 per source in the JSON), because a high shingle overlap can still
  be a different problem with different numbers.
- **Decision rule:** if at most 1% of a val subset's problems (≈ 2 problems) have a confirmed near-duplicate, we
  report it and change nothing; it is below the noise of a subset score. If more, the affected training documents
  are removed with a filter and the effect on the score is discussed. A new full training run is not possible
  before the deadline, so the discussion would rest on how many problems could be affected.

## 4. Test run (before submission)

MBPP and GSM8K SFT sources: 0 training documents at Jaccard ≥ 0.5 or containment ≥ 0.9. 15 MBPP documents reach
containment 0.7–0.82, all sibling tasks (examples above). GSM8K SFT solutions contain 31 of the 200 arithmetic
expressions, in 240 documents (C2). 0.3 s and 1 s on 2 cores.

## 5. Limitations

- Shingle overlap does not catch *semantic* duplicates: the same problem fully reworded, or translated into code.
  An embedding search would, but it would need a model (declared C_data) and a threshold we cannot validate in time.
- FineWeb and SmolTalk answers (as opposed to questions) are not checked against problem texts.
- The val suite is a sample of the hidden test suite. A clean result on val makes contamination of the hidden
  suite unlikely, but it does not exclude it.

## 6. Results

Job 5342530 took 2 min 6 s on 8 cores: 2.5M documents (SFT and RL in seconds, FineMath 79 s, CodeParrot 31 s). Log:
`slurm_logs/contamination-5342530.out`. Data, including the 15 closest pairs per source:
`results/contamination_check.json`.

### 6.1 Near-duplicates (C1, C3)

| kind | source | docs | docs J ≥ 0.5 | docs C ≥ 0.7 | docs C ≥ 0.9 | **val problems flagged** (J ≥ 0.7 or C ≥ 0.9) |
|---|---|---|---|---|---|---|
| SFT | gsm8k | 7,100 | 0 | 0 | 0 | **0** |
| SFT | mbpp | 446 | 0 | 15 | 0 | **0** |
| SFT | smoltalk | 46,000 | 0 | 1 | 0 | **0** |
| SFT | tinygsm_200k | 200,000 | 0 | 0 | 0 | **0** |
| SFT | metamathqa | 233,209 | 0 | 0 | 0 | **0** |
| SFT | magicoder | 37,784 | 0 | 2 | 0 | **0** |
| RL | gsm8k | 7,098 | 0 | 0 | 0 | **0** |
| RL | tinygsm | 50,000 | 0 | 0 | 0 | **0** |
| RL | mbpp | 420 | 0 | 15 | 0 | **0** |
| pretrain | finemath | 1,463,506 | (not computed) | 88 | 0 | **0** |
| pretrain | codeparrot | 470,278 | (not computed) | 0 | 0 | **0** |

**No val problem has a near-duplicate in any training source at the flag level.** No training text reaches
Jaccard 0.5 against any val problem (pretraining excluded, where Jaccard is not meaningful). Containment never
reaches 0.9.

All matches between containment 0.7 and 0.9 were inspected by hand (the closest ones in the JSON). They are all
mbpp_easy problems, and none is a copy:
- **MBPP train/RL** (10 val problems, C ≤ 0.82, J ≤ 0.36): sibling tasks from the same dataset with a different
  specification, e.g. val "find the first digit of a given number" vs train "find the first digit **in factorial**
  of a given number", or "smallest integers ... using heap queue" vs "**largest** integers ...".
- **SmolTalk** (1, C 0.78): "find smallest number in a list" vs "find the **second** smallest number in a list".
- **Magicoder** (1, C 0.71): "find the nth hexagonal number" vs a different sequence problem.
- **FineMath** (15 val problems in 88 pages, C ≤ 0.875): long web pages (Math Central, an algorithms summary, an
  Excel rounding tutorial) that contain the short generic wording of an MBPP prompt, e.g. "to find the volume of a
  cone" or "the diameter of a circle". The MBPP prompts are 7–15 words, so a few common 3-grams give a high
  containment. These pages teach the concept, not the test's function and tests.

GSM8K-style problems (gsm8k_easy, python_math) have **no match at all**, not even at containment 0.7. That includes
MetaMathQA's rewrites and TinyGSM's generated problems, the two sources where paraphrased test problems were the main
concern.

### 6.2 Arithmetic exposure (C2)

| source | docs containing a val expression | val arithmetic problems whose expression occurs (of 200) |
|---|---|---|
| SFT metamathqa | 6,344 | 44 |
| SFT gsm8k / RL gsm8k | 240 | 31 |
| SFT smoltalk | 487 | 31 |
| SFT tinygsm_200k | 1,087 | 31 |
| RL tinygsm | 276 | 22 |
| SFT magicoder | 47 | 12 |
| SFT mbpp, RL mbpp | 0 | 0 |

(C2 was not run on pretraining. The pretraining rows of the JSON show 0 because the check is skipped there, not
because nothing was found.)

Up to 44 of the 200 arithmetic expressions (22%) appear somewhere in an SFT source, almost always as an
intermediate step of a word-problem solution ("12 * 5 = 60"). Several sources match exactly 31 problems. This
suggests the same set of expressions with small, common operands, but the JSON stores only counts, so this is not
verified. This is exposure to the arithmetic
*fact*, which is what SFT on math data is meant to teach. The val problem itself, "What is A op B?", is a generic
template, not a copied item. We report it but do not treat it as contamination, and we do not filter on it:
removing every math solution that contains a common product would remove a large part of the math SFT data.

### 6.3 Decision

By the rule in §3, **no action**. Confirmed near-duplicates: 0 per subset, below the 1% threshold in every subset.
The pipeline's exact n-gram decontamination is sufficient for our data at the resolution of shingle overlap. For
the report (requirement (a)):
- the manifest counts of exact-match removals (finemath 14, mbpp 5, smoltalk 5, tinygsm 1);
- this near-duplicate check: 0 additional problems across 2.5M documents;
- the arithmetic exposure as a caveat on math/arithmetic: 22% of its expressions occur in SFT solutions.

Limitations (§5) still apply. Semantic paraphrases beyond shingle overlap are not detected.

## 7. Data-integrity check: the `_Spill.clear()` stale-read bug (2026-12-16)

**Question.** Someone on the course forum reported a bug in `nanochat/datapipe.py` (`_Spill.clear()`) that appears
"on some file systems". Are our built datasets affected? `datapipe.py` is on the do-not-modify list, and upstream has
no fix (upstream/main = a5c7c4a, the same as our base).

**Mechanism.** `build_source` uses one spill file per source. For pretraining sources, after each raw part it reads
the part's kept documents back in shuffled order. `clear()` then truncates the file, and the next part is written
from offset 0 again. The reader handle opened in `_Spill.get()` stays open across the truncate. CPython's
`BufferedReader` serves a seek that lands inside its cached window without reading the file, so a read of the new
part can return bytes of the previous part. We reproduced this in a few lines on both local disk and GPFS. The
window is `st_blksize` bytes, which is where the file system matters: 256 KiB on the GPFS home where our spills
lived, 4 KiB on typical local disks. A stale read either:
- garbles the document (fragments of old documents), and the real document is lost; or
- crashes the build with a UTF-8 decode error. None of our builds crashed.

SFT and RL sources never call `clear()`. The pretraining val split is written before the first `clear()`.

**Check** (`scripts/spill_integrity_check.py`, job 5351385, `results/spill_integrity.json`). For each built
pretraining source, we computed the pipeline's own digest for every train and val document. This is the SHA-1 of the
whitespace-normalized text, truncated to 8 bytes. We required three things:
1. every digest occurs in the raw shards the source was built from;
2. no digest occurs twice (the pipeline exact-dedups before spilling);
3. the document counts equal the manifest.

| Source | Train docs | Not in raw | Duplicates | Counts = manifest |
|---|---|---|---|---|
| codeparrot | 470,278 | 0 | 0 | yes |
| codeparrot_dedup | 370,468 | 0 | 0 | yes |
| finemath | 1,463,506 | 0 | 0 | yes |
| fineweb | 4,182,360 | 0 | 0 | yes |
| fineweb_6 | 6,264,401 | 0 | 0 | yes |
| fineweb_cqf_hash_k25 | 1,564,001 | 0 | 0 | yes |
| fineweb_cqf_minilm256_k10 | 624,441 | 0 | 0 | yes |
| fineweb_cqf_minilm256_k25 | 1,564,080 | 0 | 0 | yes |
| fineweb_cqf_minilm256_k50 | 3,130,110 | 0 | 0 | yes |

Each source also has 2,000 val documents, which pass the same checks.

**Decision.** None of our builds was hit by the bug, so no action is needed. All runs, including the submitted model
(finemath + codeparrot), trained on uncorrupted data. This is consistent with the small exposure: one ≤256 KiB window
per part boundary, against parts of hundreds of MB. Future rebuilds could be hit, so rerunning the check after a
rebuild is cheap insurance: about 5 minutes on 8 cores.

### 7.1 A fresh rebuild was hit (2026-12-16)

To test the experiment runner as the project description asks (§5.3.7), we ran `runs/experiment.sh` unchanged from a
fresh `git clone` of commit `c1f6778` with an empty `NANOCHAT_BASE_DIR` (`/scratch/brodner/nanochat_fresh`, GPFS,
`st_blksize` 256 KiB like the original; job 5351663). It downloaded the raw shards again and rebuilt every source.

| Built item | Fingerprint, original (submission) | Fingerprint, fresh rebuild |
|---|---|---|
| fineweb, fineweb_6, finemath | match | match |
| 6 SFT sources, 3 RL problem sets, tokenizer | match | match |
| **codeparrot** | **`e67c4bd81119…`** | **`00fd9e700dc9…`** |

**What differs:**
- The 10 raw CodeParrot shards are byte-identical (`cmp`), and so are all stage counts (raw 477,028, duplicates
  4,750, train 470,278, val 2,000).
- 3 of the 4 output files are identical. `train/part_00001.parquet` is 195 bytes shorter in the fresh build, and
  exactly **one row differs** (row 86,195).
- In the original, that row is a complete Python file (`# pylint: skip-file …`, 5,151 characters). In the fresh
  build, it is a 5,151-character piece that starts mid-file (`    self.assertEqual(xm.dtype, x.dtype) …`).
- `scripts/spill_integrity_check.py` on the fresh build: `not_in_raw: 1`, that row. That is the signature of a stale
  spill read: the right byte length, the previous part's bytes, and the real document lost. On the original build:
  0.

**Conclusions:**
1. **Our submitted data is the correct build.** The submitted model's lineage records the fingerprint
   `e67c4bd81119…`, and that build passes the integrity check.
2. **The bug can fire on a rebuild with identical inputs, code and file system.** Both builds had the same raw files,
   the same code (pipeline 1.1) and a 256 KiB block size, yet only one was hit. We have not determined what varies
   between the runs. In any case, the outcome is not reproducible from build to build.
3. **Consequence for grading.** The graders rebuild the data and compare fingerprints (project description §2.1,
   step 4). Their rebuild of `codeparrot` may differ from ours by one document through this bug, with no change on our
   side. We cannot work around it: `nanochat/datapipe.py` and `scripts/prepare_data.py` are on the do-not-modify
   list. We therefore document it here and in the data card, and report it to the course staff on the forum.
4. **How to tell which build is correct:** run `python scripts/spill_integrity_check.py --sources codeparrot`. A
   correct build has `not_in_raw: 0` and `duplicates: 0`.

The effect on training is negligible: 1 of 470,278 documents, and CodeParrot is cropped to its first row anyway
(`mixture_study.md` §7.4b). The fresh run trains on its own (corrupted) build, so its score is still a valid
reproduction test of the recipe.
