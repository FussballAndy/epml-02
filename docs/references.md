# References used in our design documents

Every source cited in `docs/*.md` or in the discussions behind them, with where it is used and the claim we rely
on. Entries marked **verify** were cited from memory: check the paper before quoting the specific number or claim
in the report. Bibliographic details (venue, arXiv id) should also be checked against the paper itself.

## Data and deduplication

- **Penedo, G., Kydlíček, H., Ben Allal, L., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., Wolf, T.
  (2024). The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale.** NeurIPS 2024, Datasets
  and Benchmarks Track. arXiv:2406.17557.
  *Used in:* `near_dedup_analysis.md` §1–3.
  *Claims:*
  - MinHash deduplication across all Common Crawl snapshots did not help, while per-snapshot deduplication did,
    so FineWeb ships deduplicated per snapshot.
  - MinHash parameters: word 5-grams, 112 hashes = 14 buckets × 8.
  - **Verify:** in older snapshots, global deduplication removed up to ~90% of the documents, and the remaining
    data was of lower quality than the removed data.
- **Lee, K., Ippolito, D., Nystrom, A., Zhang, C., Eck, D., Callison-Burch, C., Carlini, N. (2022).
  Deduplicating Training Data Makes Language Models Better.** ACL 2022. arXiv:2107.06499.
  *Used in:* `near_dedup_analysis.md` §2 (exact-substring deduplication with suffix arrays, rejected because it
  would change document text).
- **Abbas, A., Tirumala, K., Simig, D., Ganguli, S., Morcos, A. S. (2023). SemDeDup: Data-efficient learning at
  web-scale through semantic deduplication.** arXiv:2303.09540.
  *Used in:* `near_dedup_analysis.md` §2 (embedding-based deduplication, rejected: needs a model, so declared
  C_data, and measures similarity of topic rather than duplication).
- **Broder, A. Z. (1997). On the resemblance and containment of documents.** Proceedings of Compression and
  Complexity of Sequences 1997, IEEE.
  *Used in:* `near_dedup_analysis.md` §2 (MinHash, unbiased estimate of Jaccard similarity).
- **Kocetkov, D., Li, R., Ben Allal, L., et al. (2022). The Stack: 3 TB of permissively licensed source code.**
  arXiv:2211.15533.
  *Used in:* `near_dedup_analysis.md` §1 and the discussion before it.
  *Claim:* near-deduplication of source code removes a large share of files. **Verify:** we said "~40%" in the
  discussion; the doc only says "a large share".
- **MinHash near-deduplication in other corpora** (`near_dedup_analysis.md` §2: "the standard choice"). **Verify
  each:**
  - Brown, T. B., et al. (2020). *Language Models are Few-Shot Learners* (GPT-3). NeurIPS 2020. Fuzzy
    deduplication with MinHashLSH.
  - Gao, L., et al. (2020). *The Pile: An 800GB Dataset of Diverse Text for Language Modeling.* arXiv:2101.00027.
  - Penedo, G., et al. (2023). *The RefinedWeb Dataset for Falcon LLM.* arXiv:2306.01116.
  - Kocetkov et al. (2022), see above.

## Repetition of training data

- **Muennighoff, N., Rush, A. M., Barak, B., Le Scao, T., Piktus, A., Tazi, N., Pyysalo, S., Wolf, T., Raffel,
  C. (2023). Scaling Data-Constrained Language Models.** NeurIPS 2023. arXiv:2305.16264.
  *Used in:* `near_dedup_analysis.md` §1 and §6.7.
  *Claims:*
  - Repeating the *whole* dataset for up to ~4 epochs is almost as good as fresh data; beyond that its value
    decays, and it vanishes at around 16 epochs.
  - Their setting is uniform repetition of the whole dataset.
- **Hernandez, D., Brown, T., Conerly, T., et al. (2022). Scaling Laws and Interpretability of Learning from
  Repeated Data.** arXiv:2205.10487.
  *Used in:* `near_dedup_analysis.md` §6.7, `dedup_code_experiment.md` §1 and §7.4.
  *Claims:*
  - Repeating a small fraction of the data many times can hurt disproportionately.
  - **Verify:** 0.1% of the data repeated 100 times degraded an 800M model to the performance of one half its size.

## Quality filtering

- **Nait Saada, T., Béthune, L., Klein, M., Grangier, D., Cuturi, M., Ablin, P. (2026). Removing Noise, not Finding
  Gold: Quality Filtering for Large-Scale Pretraining.** ICML 2026. https://openreview.net/forum?id=2taaKYQR7h (first
  version, 2025: *The Data-Quality Illusion: Rethinking Classifier-Based Quality Filtering for LLM Pretraining*.)
  *Used in:* `cqf_experiment.md` (the method: sBert embeddings, L2 logistic regression, top fraction k).
  *Claims* (read in the text of the first version):
  - CQF improves downstream accuracy, but not necessarily the loss on the HQ set.
  - With openwebmath as HQ set, a too small k hurts.
  - Classifiers can pick up document length when the HQ texts are short.
- **Reimers, N., Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.** EMNLP 2019.
  arXiv:1908.10084. **Verify.** *Used in:* `cqf_experiment.md` D3 (the encoders `all-MiniLM-L6-v2` and
  `all-mpnet-base-v2`, Hugging Face, `sentence-transformers`).

## Data mixtures

- **Ye, J., Liu, P., Sun, T., Zhou, Y., Zhan, J., Qiu, X. (2024). Data Mixing Laws: Optimizing Data Mixtures by
  Predicting Language Modeling Performance.** arXiv:2403.16952.
  *Used in:* `mixture_study.md` D1 (fitting a function of the mixture proportions to predict the best mixture).
  **Verify** the authors and the arXiv id.
- **Liu, Q., Zheng, X., Muennighoff, N., Zeng, G., Dou, L., Pang, T., Jiang, J., Lin, M. (2024). RegMix: Data
  Mixture as Regression for Language Model Pre-training.** arXiv:2407.01492 (ICLR 2025).
  *Used in:* `mixture_study.md` D1, D3.
  *Claim:* mixtures chosen by regression on small proxy models transfer to larger models. **Verify:** we said that
  rankings transfer "well" from much smaller models.
- **Xie, S. M., Pham, H., Dong, X., Du, N., Liu, H., Lu, Y., Liang, P., Le, Q. V., Ma, T., Yu, A. W. (2023).
  DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining.** NeurIPS 2023. arXiv:2305.10429.
  *Used in:* `mixture_study.md` D3 (choosing domain weights with a small proxy model and using them for a larger
  one).
- **Scheffé, H. (1958). Experiments with mixtures.** Journal of the Royal Statistical Society, Series B, 20(2),
  344–360.
  *Used in:* `mixture_study.md` D1, `scripts/mixture_fit.py` (simplex-lattice designs and the linear and quadratic
  Scheffé mixture polynomials).

## Scaling and compute allocation

- **Hoffmann, J., Borgeaud, S., Mensch, A., et al. (2022). Training Compute-Optimal Large Language Models
  (Chinchilla).** NeurIPS 2022. (Cited in the project description.)
  *Used in:* `report_requirements.md` (c) (≈20 tokens per parameter is compute-optimal).
- **Kaplan, J., McCandlish, S., Henighan, T., et al. (2020). Scaling Laws for Neural Language Models.**
  arXiv:2001.08361. (Cited in the project description.)
  *Background for* `report_requirements.md` (c).
- **Karpathy, A. (2025). nanochat.** https://github.com/karpathy/nanochat. (The starter code; cited in the project
  description.)
  *Used in:* `report_requirements.md` (c) (tuned ratio of ~12 tokens per parameter, as printed by
  `scripts/plan_budget.py`).

## Supervised fine-tuning data

- **Yu, L., Jiang, W., Shi, H., et al. (2024). MetaMath: Bootstrap Your Own Mathematical Questions for Large
  Language Models.** ICLR 2024. (Cited in the project description.)
  *Used in:* the SFT deduplication discussion.
  *Claim:* MetaMathQA consists of many rewritten variants (rephrasings, backward questions) of the GSM8K training
  problems, and this variety improves math reasoning.
- **Zhou, C., Liu, P., Xu, P., et al. (2023). LIMA: Less Is More for Alignment.** NeurIPS 2023. arXiv:2305.11206.
  *Used in:* the SFT deduplication discussion (diversity and quality of SFT data matter more than quantity).
- **Liu, B., Bubeck, S., Eldan, R., et al. (2023). TinyGSM: achieving >80% on GSM8k with small language models.**
  arXiv:2312.09241. (Cited in the project description; dataset `tinygsm`.)
- **Wei, Y., Wang, Z., Liu, J., Ding, Y., Zhang, L. (2023). Magicoder: Source Code Is All You Need.**
  arXiv:2312.02120. (Dataset `magicoder`, OSS-Instruct.) **Verify** the authors.
- **Ben Allal, L., Lozhkov, A., Bakouch, E., et al. (2025). SmolLM2: When Smol Goes Big.** arXiv:2502.02737.
  (Cited in the project description; datasets `smoltalk` and `finemath`.)

## Evaluation data (from the project description)

- **Cobbe, K., et al. (2021). Training Verifiers to Solve Math Word Problems (GSM8K).** arXiv:2110.14168.
- **Austin, J., et al. (2021). Program Synthesis with Large Language Models (MBPP).** arXiv:2108.07732.
  *Used in:* `report_requirements.md` (a): MBPP's non-test splits contain problems of its test split.
- **Koncel-Kedziorski, R., et al. (2016). MAWPS: A Math Word Problem Repository.** NAACL-HLT 2016.
- **Gao, L., et al. (2023). PAL: Program-aided Language Models.** ICML 2023.

## Software

- **datasketch** (MinHash, MinHashLSH), version 2.0.0. https://github.com/ekzhu/datasketch.
  *Used by:* `scripts/near_dedup_analysis.py`, `my_filters.py`.
- **SciPy** (`scipy.sparse.csgraph.connected_components`), version 1.15.3.
  *Used by:* `scripts/near_dedup_analysis.py`.
