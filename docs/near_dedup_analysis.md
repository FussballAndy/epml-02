# Near-duplicate analysis of the pretraining data

This document records the design of our near-duplicate analysis and the reasons for it, for the report
(data section, and the decontamination/deduplication analysis the rubric asks for). Results are added in §6 when
the run has finished. Code: `scripts/near_dedup_analysis.py`; job: `runs/near_dedup_analysis.slurm`;
output: `results/near_dedup.json`.

## 1. Question and motivation

Should near-deduplication be one of the data levers of our study, and if so, for which source?

The FineWeb authors (Penedo et al., 2024) found that MinHash deduplication *across* all Common Crawl snapshots
did not improve their models, and sometimes hurt. In older snapshots it removed up to ~90% of the documents, and the
documents that remained were of lower quality than those removed. Deduplication *within* each snapshot worked
better, so FineWeb is released with per-snapshot MinHash deduplication already applied. Their concern is a
corpus where deduplication reduces the available tokens and shifts the quality of what remains.

Our setting differs in three ways, which is why we measure before we train:

1. **We are not data-constrained.** Every source is read for one epoch (baseline decision D4), and FineWeb offers
   15 shards of which we use 6. Removed documents can be replaced by more shards, so the token supply is not the
   limiting factor that it was for FineWeb.
2. **Our sources start from different levels of deduplication.**
   - FineWeb: near-deduplicated per snapshot, and our pipeline's exact deduplication removed only 0.15% of
     `fineweb_6`.
   - FineMath: built from Common Crawl, so it may overlap with FineWeb.
   - CodeParrot-clean: only *exact*-hash deduplicated. Near-duplicate code (forks, vendored libraries, licence
     headers, generated files) is common: near-deduplicating The Stack (Kocetkov et al., 2022) removed a large
     share of the files.
3. **Small amounts of repetition are cheap.** Muennighoff et al. (2023) found that repeating data for up to about
   4 epochs costs little compared with fresh data, so a few percent of duplicates should hardly matter. A
   large duplicate share in one source, however, also shifts the effective mixture, because a few templates are
   over-represented.

**Hypotheses** (stated before the run):
- **H1.** `fineweb_6` has few remaining near-duplicates (< 5% of documents).
- **H2.** `codeparrot` has many (> 20%).
- **H3.** `finemath` and `fineweb_6` share some documents, because both come from Common Crawl.

**Decision rule** (fixed before seeing the results):
- A source with less than 5% removable documents is reported as analysis only, and no training runs are spent on it.
- A source with more than 20% removable documents gets a near-dedup filter experiment at proxy scale
  (`PT_ITERS=2520`, full-budget baseline §5). The removed tokens are replaced by additional shards, so the
  epoch count stays at 1.
- Between 5% and 20%, we decide by the content of the largest clusters (boilerplate or genuine repetition).

## 2. Why MinHash

| Option | What it finds | Why (not) |
|---|---|---|
| Exact hashing of whole documents | byte-identical copies | Already done by the course pipeline (`nanochat/datapipe.py`): it misses copies that differ in a date, a header or whitespace. |
| Suffix arrays, exact substrings (Lee et al., 2022) | repeated spans inside documents | Removing spans would change the text of documents, which the course rules forbid (a filter may only keep or drop whole documents). |
| Embedding-based (SemDeDup, Abbas et al., 2023) | semantically similar documents | Needs a neural model over 8M documents (compute that must be declared as C_data), and "similar topic" is a quality question, not duplication. |
| **MinHash + LSH (Broder, 1997)** | documents with high Jaccard similarity of their word n-gram sets | **Chosen.** |

Why MinHash with LSH is the right tool here:
- **It measures the right thing.** The Jaccard similarity of 5-gram sets is high exactly when two documents share
  most of their text, which is what "near-duplicate" means.
- **It is unbiased.** The fraction of equal MinHash values is an unbiased estimate of the Jaccard similarity.
- **It scales.** Banding (LSH) finds candidate pairs in roughly linear time instead of comparing all
  ~3·10¹³ pairs of our 8.2M documents.
- **It costs no model compute** (C_data = 0) and is fully reproducible (fixed seeds).
- **It is the method FineWeb itself used.** With the same parameters, our rates are directly comparable with
  theirs. It is also the standard choice for this task (GPT-3, The Pile, RefinedWeb and The Stack all used MinHash
  near-deduplication).

## 3. Parameters

| Parameter | Value | Reason |
|---|---|---|
| Normalization | lowercase, words = `\w+` (punctuation dropped) | Close to FineWeb's text normalization; formatting differences do not hide duplicates. |
| Shingles | word 5-grams, as a set | FineWeb's choice. Documents of fewer than 5 words are one shingle. |
| Hash functions | 112 (datasketch `MinHash`, seed 1) | FineWeb's choice. |
| LSH | 14 bands × 8 rows | FineWeb's choice. |
| "Verified" threshold | estimated Jaccard ≥ 0.75 | Close to where FineWeb's band setting detects 77% of pairs. It removes LSH false positives. |
| Scope | all training documents of `fineweb_6`, `finemath`, `codeparrot` (8.2M) | See below. |
| Policy | keep the first document of every cluster | As in FineWeb; the rest are "removable". |

The probability that LSH makes two documents with Jaccard similarity s candidates is 1 − (1 − s⁸)¹⁴:

| s | 0.5 | 0.6 | 0.69 | 0.75 | 0.8 | 0.85 | 0.9 |
|---|---|---|---|---|---|---|---|
| P(candidate) | 5% | 21% | 50% | 77% | 92% | 99% | >99.9% |

**Every document, not a sample.** A random sample of a fraction p finds a duplicate pair only if both copies are
sampled, so it sees only about a fraction p of the duplicate pairs. A 10% sample would underestimate the
duplicate rate about tenfold. We therefore hash every document (8 cores, ~1.5 h).

**All sources in one index.** Duplicates are counted both within each source (the "removable" rate of a source
filter) and in the whole mixture, which also finds copies shared between sources (H3).

## 4. Implementation decisions

- **Dependencies:** `datasketch` (MinHash) and `scipy` (connected components) were added to `pyproject.toml` and
  `uv.lock`, so `uv sync` installs them for every runner and for the graders. `uv add` installed the CPU build of
  torch, which we replaced with the CUDA build (`uv sync --extra gpu`). The lock file still resolves both the
  `gpu` and the `cpu` extra.
- **LSH banding with numpy instead of `datasketch.MinHashLSH`.** MinHashLSH keeps 14 Python dictionary entries per
  document (~20 GB for 8.2M documents, close to our 46 GB limit) and links every pair of a bucket, which grows
  quadratically for template pages with thousands of copies. Our banding sorts a 64-bit key of each band and
  links every bucket member to the bucket's first document. This gives the same clusters (connected components)
  with linear memory. The self-test checks that the partition is identical to MinHashLSH's on synthetic clusters
  of near-copies.
- **Self-test** (`--self-test`, run before every analysis). Synthetic documents of 400 random words, with a
  fraction of their words replaced:

  | Words changed | True Jaccard | MinHash estimate | Detected |
  |---|---|---|---|
  | 0% | 1.000 | 1.000 | 100% |
  | 1% | 0.906 | 0.905 | 100% |
  | 3% | 0.751 | 0.752 | 77.7% |
  | 5% | 0.630 | 0.631 | 29.0% |
  | 10% | 0.417 | 0.419 | 1.0% |
  | 20% | 0.193 | 0.194 | 0% |

  There were 0 candidate pairs among 300 unrelated documents. The estimates match the true Jaccard similarity, and
  the detection rates match the theoretical curve of §3 (77% at 0.75, 30% at 0.63). Numpy banding and MinHashLSH
  gave the identical partition (155 clusters).
- **Two counts.** "LSH" counts every candidate pair as a duplicate (FineWeb's protocol). "Verified" counts only
  pairs whose MinHash-estimated Jaccard is ≥ 0.75. The truth is bracketed by the two.

## 5. Limitations

- **Code:** dropping punctuation and operators (`\w+`) can make code files that differ only in operators look
  identical. Code near-duplicate rates may therefore be slightly overestimated, which is why the largest clusters
  are inspected (`largest_clusters` in the output).
- **Star linking:** in the verified mode, a bucket member is only checked against the bucket's first document. A
  member similar to another member but not to the first can be missed, which slightly underestimates the
  verified rate.
- **What is measured:** only the train split of each source, which is what pretraining reads. The analysis
  measures duplication, not whether the duplicates are useful (e.g. repeated licence headers vs repeated textbook
  pages); the example clusters are the qualitative check.
- **Different statistic from FineWeb's:** FineWeb's removal rates refer to whole snapshots. Ours refer to a small
  random sample of an already-deduplicated corpus, so the two are not the same statistic. The method and
  parameters are the same.

## 6. Results

Job `near_dedup` (5313893), 16 min on 8 cores: 8,198,185 documents hashed in 916 s, then 327,225 LSH candidate pairs,
of which 222,608 (68%) have an estimated Jaccard ≥ 0.75. The self-test passed as in §4. Log:
`slurm_logs/near_dedup-5313893.out`; full output with example clusters: `results/near_dedup.json`.

### 6.1 Removable share per source (keep one document per cluster)

| Source | Documents | Removable docs (LSH) | (verified) | Removable chars (LSH) | (verified) |
|---|---|---|---|---|---|
| `fineweb_6` | 6,264,401 | 0.20% | **0.07%** | 0.14% | 0.08% |
| `finemath` | 1,463,506 | 5.98% | **3.78%** | 6.75% | 4.15% |
| `codeparrot` | 470,278 | 26.91% | **22.37%** | 37.13% | **33.26%** |
| whole mixture | 8,198,185 | 2.77% | 2.02% | 7.44% | 6.19% |

### 6.2 Cluster sizes (verified; number of clusters)

| Source | 2 copies | 3–10 | 11–100 | > 100 | Documents in clusters |
|---|---|---|---|---|---|
| `fineweb_6` | 3,921 | 73 | 13 | 0 | 8,360 |
| `finemath` | 39,209 | 4,427 | 224 | 2 | 99,116 |
| `codeparrot` | 32,235 | 19,086 | 589 | 12 | 157,116 |

### 6.3 Largest clusters (qualitative check)

- **`fineweb_6`:** the largest cluster has 32 copies (a book-review page template). Others are copies of one
  spam text about hacked web servers (18–24 copies each, mean estimated Jaccard 0.83–0.87 to the first member).
- **`finemath`:** site templates. Examples:
  - 112 LibreTexts pages that share a long block of LaTeX macro definitions, with different chapters;
  - 111 and 81 NRICH "Search by Topic" listing pages;
  - 64 MATLAB Cody solution pages of the same problem;
  - 64 GMAT question pages.

  The shared boilerplate makes these near-duplicates by 5-gram overlap even when the mathematical content differs.
- **`codeparrot`:** generated and vendored files.
  - 1,169 `conf.py` files generated by `sphinx-quickstart` for different projects;
  - 898 OpenERP modules with the same header;
  - 476, 389 and 249 files dominated by the same long licence text (MIT, BSD/Google, Hewlett-Packard).

  Mean estimated Jaccard to the first member is 0.60–0.80. That is below the 0.75 threshold for some clusters,
  because clusters are connected components and grow by chaining (A≈B, B≈C, but A and C are less similar).

### 6.4 Cross-source duplicates

Only 459 verified pairs cross sources: 404 clusters span `fineweb_6` + `finemath`, and 17 span `finemath` + `codeparrot`.

### 6.5 Hypotheses

- **H1 confirmed.** `fineweb_6` has 0.07–0.20% removable documents, far below 5%. This is what FineWeb's
  per-snapshot deduplication leads one to expect.
- **H2 confirmed.** `codeparrot` has 22–27% removable documents and 33–37% removable characters. Duplicates are
  longer than average, and 12 verified clusters have more than 100 copies.
- **H3 confirmed, but negligible.** FineMath and FineWeb share copies (404 clusters), about 0.03% of FineMath.

### 6.6 Decisions (by the rule of §1)

- **`fineweb_6`: no deduplication experiment.** At 0.07–0.20% removable, near-dedup changes almost nothing that
  pretraining reads: a fraction of a percent of the web half of the mixture. We report it as a negative
  analysis result. It supports FineWeb's finding that further deduplication of FineWeb is not worth it, and in
  our case for an even simpler reason: there is almost nothing left to remove.
- **`codeparrot`: a near-dedup filter experiment is warranted** (> 20%). About a third of the code tokens the
  model reads are near-copies, dominated by generated configuration, boilerplate modules and licence text.
  - **What it changes:** besides removing repetition, it also changes *what* code is read (fewer licence
    headers and generated files), which plausibly matters for mbpp_easy, our weakest subset.
  - **Constraint:** the catalog has only 10 CodeParrot shards, and all are used. At full budget, deduplicated
    CodeParrot (~1.0B tokens instead of ~1.5B) is slightly smaller than the ~1.1B document tokens the 20%
    mixture share needs, so it would be read about 1.1 times. At proxy scale (`PT_ITERS=2520`, ~0.4B needed)
    it still fits in one epoch. The removed tokens can therefore not be replaced by new shards as planned in
    §1, and the experiment must state this.
  - *Correction (2026-12-16; `mixture_study.md` §7.4):* the token counts in this bullet are superseded.
    - **Source sizes:** CodeParrot has 2.37B tokens per epoch, not ~1.5B. The deduplicated source has 1.65B, not
      ~1.0B (3.34B characters at 2.03 characters/token).
    - **Tokens read by the 20% share:** about 1.47B at full budget, not ~1.1B; 0.53B at proxy scale.
    - **Consequence:** the deduplicated source would be read about 0.89 times at full budget, so it would *not*
      repeat, contrary to "about 1.1 times" above. That the removed tokens cannot be replaced by new shards
      still holds.
- **`finemath`: in the grey zone of the rule, no separate experiment.** 3.8% (verified) to 6.0% (LSH) is
  removable. The largest clusters show site boilerplate (macro headers, listing pages) with different content,
  where near-dedup by 5-gram overlap would also drop genuinely different math pages. We do not spend a training
  run on it; if the CodeParrot experiment helps, FineMath can be added at low cost.

### 6.7 Note added after the run: repetition literature

§1 point 3 cites Muennighoff et al. (2023, "Scaling Data-Constrained Language Models", NeurIPS) for the
harmlessness of repetition. Their result concerns repeating the *whole* dataset uniformly (up to ~4 epochs ≈
fresh data). Corpus duplicates are not uniform: a few documents are repeated many times. For that case,
Hernandez et al. (2022, "Scaling Laws and Interpretability of Learning from Repeated Data", arXiv:2205.10487)
found that repeating a small fraction of the data many times can hurt substantially (0.1% of the data repeated
100 times degraded an 800M model to the performance of one half its size). The cluster-size distribution of §6.2
is therefore the relevant statistic, not only the removable share. It strengthens the CodeParrot decision
(12 clusters with more than 100 copies, the largest with 1,169) and does not change the FineWeb decision (no
cluster above 100).

### 6.8 Limitations of these results

- **Chaining:** clusters are connected components, so the largest clusters partly consist of files that are only
  similar through intermediates (mean estimated Jaccard to the first member is 0.60–0.70 in the three largest
  CodeParrot clusters). Keep-one-per-cluster may therefore remove some genuinely distinct files.
- **Licence headers:** because licence text dominates the 5-gram sets of short files, files with different code
  but the same long licence count as duplicates. For training this is defensible (the shared licence text *is*
  repeated), but it means "removable" is not the same as "redundant code".
- The streaming filter that an experiment would use (keep a document unless an earlier one is a near-duplicate)
  is not exactly the cluster policy measured here, and should be checked against these rates.
