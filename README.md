# PicoChat: Data-Centric Optimization of NanoChat Under Compute and Time Budgets

**CS-433 Machine Learning (Fall 2026) — Project 2, Option A (Build Your Own LLM), EPFL**

We study how far **data-centric interventions alone** can push math reasoning and Python code generation in a 110M-parameter LLM (`d12`) trained from scratch under a strict compute cap ($B = 3\times 10^{18}$ FLOPs) and limited shared-cluster GPU time. Holding the architecture, Muon+AdamW optimizer, fixed 32k BPE tokenizer, and per-stage FLOP budgets constant for iso-FLOP ablations, we combine:

1. **Web-free 50/50 FineMath/CodeParrot pretraining (`M6`)** for 7,000 steps (3.67B tokens, 94.67% of $B$),
2. **Balanced 200-step SFT** across catalog math, code, and chat sources (2.70% of $B$), and
3. **Math-only RL** ($2\times 10^7$ math tokens, 0 code tokens; 0.70% of $B$) to eliminate no-KL code-RL syntax collapse on `mbpp_easy`.

This raises validation accuracy (L40S, greedy official solver, 638 problems) from **6.74%** (reproduced course baseline) and **22.96%** (full-budget baseline) to **31.93%** at **98.07% of $B$** ($C_{\text{data}} = 0$).

> All upstream starter-kit files (`nanochat/`, `solvers/`, `tasks/`, and all original training/evaluation/data-pipeline scripts in `scripts/`) are **unmodified** relative to starter commit `a5c7c4a`. The codebase is adapted from [nanochat](https://github.com/karpathy/nanochat) (MIT license).

---

## 1. Results Summary

| Model / Milestone | PT Mix (W/M/C) | $C_{\text{pretrain}}$ | $C_{\text{SFT}}$ | $C_{\text{RL}}$ (M/C tok) | % of $B$ | `arith` | `gsm8k` | `py_math` | `mbpp` | **Score** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Course baseline (reproduced) | 100/0/0 (2.5k) | $1.022\times 10^{18}$ | $3.45\times 10^{16}$ | $0$ | 35.2% | 2.5 | 5.4 | 19.0 | 0.0 | **6.74** |
| + Math & Code PT (course SFT) | 50/30/20 (2.5k) | $1.022\times 10^{18}$ | $3.45\times 10^{16}$ | $0$ | 35.2% | 3.5 | 9.5 | 29.5 | 2.2 | **11.18** |
| + 7,000 PT steps (course SFT) | 50/30/20 (7.0k) | $2.840\times 10^{18}$ | $3.45\times 10^{16}$ | $0$ | 95.8% | 3.5 | 8.8 | 38.0 | 1.1 | **12.86** |
| Proxy baseline (A), new SFT | 50/30/20 (2.5k) | $1.022\times 10^{18}$ | $8.11\times 10^{16}$ | $0$ | 36.8% | 4.5 | 27.9 | 52.5 | 4.4 | **22.32** |
| Full-budget baseline, SFT | 50/30/20 (7.0k) | $2.840\times 10^{18}$ | $8.11\times 10^{16}$ | $0$ | 97.4% | 10.0 | 27.2 | 51.0 | 4.4 | **23.15** |
| Full-budget baseline, RL (B) | 50/30/20 (7.0k) | $2.840\times 10^{18}$ | $8.11\times 10^{16}$ | $2.12\times 10^{16}$ ($10^7$/$10^7$) | 98.1% | 12.0 | 29.3 | 49.5 | 1.1 | **22.96** |
| Full-budget + Math-only RL (R1) | 50/30/20 (7.0k) | $2.840\times 10^{18}$ | $8.11\times 10^{16}$ | $2.10\times 10^{16}$ ($2{\cdot}10^7$/0) | 98.1% | 11.5 | 32.0 | 52.5 | 1.1 | **24.27** |
| `M6` proxy, SFT | 0/50/50 (2.5k) | $1.022\times 10^{18}$ | $8.11\times 10^{16}$ | $0$ | 36.8% | 12.0 | 23.1 | 55.5 | **7.7** | **24.58** |
| `M6` full budget, SFT | 0/50/50 (7.0k) | $2.840\times 10^{18}$ | $8.11\times 10^{16}$ | $0$ | 97.4% | 15.0 | 36.7 | **63.5** | 4.4 | **29.91** |
| **Submitted (`rl:d12_final`)** | **0/50/50 (7.0k)** | **$2.840\times 10^{18}$** | **$8.11\times 10^{16}$** | **$2.09\times 10^{16}$ ($2{\cdot}10^7$/0)** | **98.07%** | **26.5** | **37.4** | **60.5** | **3.3** | **31.93** |

All models above declare $C_{\text{data}} = 0$. The written report is in [`report/latex-template.pdf`](report/latex-template.pdf) (source: [`report/latex-template.tex`](report/latex-template.tex)), and the packaged submission (`submission_final/`, checkpoint + tokenizer + manifests + data card) is hosted on [Google Drive](https://drive.google.com/drive/folders/1bXjju2yb9-Mkd6rVkubFXY-YhdVnN3R3?usp=sharing) *(files will be uploaded as soon as cluster access is restored)*.

---

## 2. Setup & Environment

Dependencies are pinned in [`pyproject.toml`](pyproject.toml) and [`uv.lock`](uv.lock) using [uv](https://docs.astral.sh/uv/) and Python **3.10** ([`.python-version`](.python-version)):

```bash
git clone <repo-url> && cd epml-02
uv sync --extra gpu          # CUDA 12.8 machines (NVIDIA L40S / A100 / H100)
# uv sync --extra cpu        # CPU-only laptops (local analysis/inspection only)
source .venv/bin/activate
```

Point `NANOCHAT_BASE_DIR` to a fast scratch filesystem with sufficient space for catalog shards, tokenizer, and checkpoints:

```bash
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
```

### Dependencies added over the starter kit
- Core runtime (unchanged from starter kit): `torch==2.9.1`, `kernels>=0.11.7`, `numpy>=1.26.0`, `pyarrow>=21.0.0`, `rustbpe>=0.1.0`, `tiktoken>=0.11.0`, `filelock>=3.19.0`, `psutil>=7.1.0`, `requests>=2.31.0`, `wandb>=0.21.3`.
- Added for exploratory data-analysis/CQF scripts only (not required by the submitted model's data pipeline): `datasketch>=2.0.0`, `scikit-learn>=1.7.0`, `scipy>=1.15.3`, `transformers>=5.0.0,<5.21` (capped `<5.21` to keep `kernels` Flash Attention compatible with `torch==2.9.1`).

---

## 3. Reproducing the Submitted Model (`runs/experiment.sh`)

[`runs/experiment.sh`](runs/experiment.sh) is the self-contained experiment runner that rebuilds the submitted model (`rl:d12_final`) from scratch and packages `submission_final/`:

```bash
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
NPROC=1 bash runs/experiment.sh          # 1 GPU (~7.5 h on 1x NVIDIA L40S)
# NPROC=8 bash runs/experiment.sh        # 8 GPUs on one node (same total FLOPs)
# sbatch runs/experiment.slurm           # EPFL SCITAS Slurm wrapper
```

### What `runs/experiment.sh` executes
1. **Data preparation (`C_data = 0`):** Builds all catalog sources declared in [`configs/data/full_budget.json`](configs/data/full_budget.json) (`fineweb` 4 shards for tokenizer, `finemath` 14 shards, `codeparrot` 10 shards, and the 6 SFT sources) plus fixed RL problem sets (`scripts/prepare_data.py --rl`).
2. **Tokenizer:** Trains the deterministic 32k BPE tokenizer on the 4 `fineweb` shards (`scripts/tok_train.py`), reusing it if already present.
3. **Pretraining (`94.67%` of $B$):** Trains `d12` (12 layers, width 768, 110M matrix params, `max_seq_len=1024`, `window_pattern=L`, `nanochat` Muon+AdamW defaults) for **7,000 steps** $\times 512 \times 1,024 = 3.67\text{B}$ tokens on [`configs/mixtures/final_m6.json`](configs/mixtures/final_m6.json) (50% FineMath / 50% CodeParrot, 0% FineWeb).
4. **Supervised Fine-Tuning (`2.70%` of $B$):** Runs **200 steps** ($\approx 103\text{M}$ slots at 98% packing) over the shuffled 107.1M-token pool `gsm8k:4,metamathqa:0.82,mbpp:8,tinygsm_200k:0.6,magicoder:0.7,smoltalk:0.33` and evaluates `sft:d12_final`.
5. **Reinforcement Learning (`0.70%` of $B$):** Runs the fixed GRPO-style RL pipeline with **math-only allocation** (`--math-tokens=2e7 --code-tokens=0`) and evaluates `rl:d12_final`.
6. **Packaging:** Runs `scripts/make_submission.py --model rl:d12_final --runner runs/experiment.sh --out submission_final`.

### Verification commands

```bash
# Verify FLOP accounting on d12
python -m scripts.check_flops

# Dry-run packaged submission exactly as graders run it (validation suite)
python -m scripts.evaluate --submission submission_final/

# Verify built pretraining sources against the upstream _Spill.clear() stale-read bug
python -m scripts.spill_integrity_check --sources finemath codeparrot
```

> **Note on packaged submission & weights:** Model checkpoints exceed GitHub's 100 MB file-size limit; the packaged submission (`submission_final/`) is hosted on [Google Drive](https://drive.google.com/drive/folders/1bXjju2yb9-Mkd6rVkubFXY-YhdVnN3R3?usp=sharing) *(files will be uploaded once cluster access is available)*. Every weight and manifest can also be rebuilt from scratch using `runs/experiment.sh`.
>
> **Note on upstream `_Spill.clear()` nondeterminism:** Auditing SHA-1 digests of our submitted build confirmed `not_in_raw=0` and `duplicates=0` for all 9 built pretraining sources (submitted `codeparrot` fingerprint: `e67c4bd81119…`). However, a fresh-directory reproducibility test (`runs/experiment.sh` on identical raw shards, commit `c1f6778`, and 256 KiB GPFS block size; job `5351663`) hit the forum-reported `_Spill.clear()` stale-read bug in immutable `nanochat/datapipe.py` on **1 of 470,278** `codeparrot` rows (`00fd9e700dc9…`, `not_in_raw=1`). Independent rebuilds on GPFS may therefore differ in `codeparrot` fingerprint by one document despite negligible training impact; `scripts/spill_integrity_check.py --sources codeparrot` verifies whether a given build is clean (`not_in_raw=0`). See [`docs/contamination_check.md`](docs/contamination_check.md) §7 for details.

---

## 4. Reproducing Ablations & Diagnostic Studies

Every experiment in the report has a pre-registered design document in `docs/`, runnable script(s) in `runs/` and `scripts/`, and saved outputs/logs in `results/` and `slurm_logs/`:

| Study | Design doc | Runner / Script | Key configs |
|---|---|---|---|
| **Course & full-budget baselines** | [`docs/full_budget_baseline.md`](docs/full_budget_baseline.md) | [`runs/baseline.sh`](runs/baseline.sh), [`runs/baseline_math_code.sh`](runs/baseline_math_code.sh), [`runs/math_code_long.sh`](runs/math_code_long.sh), [`runs/full_budget.sh`](runs/full_budget.sh) | `configs/data/full_budget.json`, `configs/mixtures/full_budget.json` |
| **MinHash near-dedup scan** | [`docs/near_dedup_analysis.md`](docs/near_dedup_analysis.md) | [`scripts/near_dedup_analysis.py`](scripts/near_dedup_analysis.py), [`runs/near_dedup_analysis.slurm`](runs/near_dedup_analysis.slurm) | — |
| **CodeParrot dedup proxy A/B** | [`docs/dedup_code_experiment.md`](docs/dedup_code_experiment.md) | [`runs/dedup_code_experiment.sh`](runs/dedup_code_experiment.sh), [`my_filters.py`](my_filters.py) | `configs/data/dedup_code.json`, `configs/mixtures/dedup_code.json` |
| **Mixture simplex (`d8`) & `d12` transfer** | [`docs/mixture_study.md`](docs/mixture_study.md) | [`runs/mixture_study.sh`](runs/mixture_study.sh), [`runs/mixture_transfer.slurm`](runs/mixture_transfer.slurm), [`scripts/mixture_fit.py`](scripts/mixture_fit.py), [`scripts/packing_analysis.py`](scripts/packing_analysis.py) | `configs/mixture_study.json`, `configs/mixtures/mix_A.json`–`mix_M7.json` |
| **Classifier quality filtering (CQF)** | [`docs/cqf_experiment.md`](docs/cqf_experiment.md) | [`scripts/cqf.py`](scripts/cqf.py), [`runs/cqf_prep.slurm`](runs/cqf_prep.slurm), [`runs/cqf_experiment.sh`](runs/cqf_experiment.sh), [`my_filters.py`](my_filters.py) | `configs/data/cqf.json`, `configs/mixtures/cqf_*.json` |
| **SFT code & RL domain ablations + error analysis** | [`docs/sft_code_rl_ablation.md`](docs/sft_code_rl_ablation.md) | [`runs/sft_code_ablation.sh`](runs/sft_code_ablation.sh), [`runs/sft_code_ablation_submit.sh`](runs/sft_code_ablation_submit.sh), [`scripts/code_error_analysis.py`](scripts/code_error_analysis.py) | `configs/data/sft_code.json` |
| **Decontamination, near-dup & spill audit** | [`docs/contamination_check.md`](docs/contamination_check.md) | [`scripts/contamination_check.py`](scripts/contamination_check.py), [`scripts/spill_integrity_check.py`](scripts/spill_integrity_check.py) | `runs/contamination_check.slurm`, `runs/spill_integrity_check.slurm` |
| **Utilities (bpb & SFT token stats)** | [`docs/report_requirements.md`](docs/report_requirements.md) | [`scripts/base_bpb.py`](scripts/base_bpb.py), [`scripts/sft_token_stats.py`](scripts/sft_token_stats.py) | — |

---

## 5. Repository Organization

```
├── configs/
│   ├── data/                  # Data build configs (baseline, full_budget, dedup_code, cqf, sft_code)
│   ├── mixtures/              # Pretraining mixture weights (final_m6.json, mix_A..M7, cqf_*, etc.)
│   └── mixture_study.json     # Simplex-lattice design specification
├── data/val/                  # Official 638-problem validation suite (unmodified)
├── docs/                      # Pre-registered experiment plans, results, references, & audit notes
├── my_filters.py              # Custom streaming filters (CodeParrot MinHash dedup, CQF masks, magicoder_fit)
├── nanochat/                  # Core GPT, Muon+AdamW, dataloader, datapipe, tokenizer (unmodified starter)
├── report/                    # IEEEtran LaTeX report (latex-template.tex, literature.bib, latex-template.pdf)
├── results/                   # Saved JSON evaluation metrics, bpb tables, audit outputs, & error breakdowns
├── runs/                      # Shell & Slurm job scripts (experiment.sh is the submission runner)
├── scripts/                   # Starter training/eval scripts (unmodified) + our diagnostic/analysis scripts
├── slurm_logs/                # Raw Slurm stdout logs for all completed runs
├── solvers/                   # Official greedy solver & sandbox evaluator (unmodified starter)
└── tasks/                     # SFT/RL task loaders & mixture wrappers (unmodified starter)
```

---

## 6. External Libraries, Models, and Datasets

- **Codebase & Frameworks:** [nanochat](https://github.com/karpathy/nanochat) (Andrej Karpathy, MIT license), PyTorch (`2.9.1`), `tiktoken` / `rustbpe`, `pyarrow`, `numpy`, `scipy`, `scikit-learn` (L2 logistic regression in exploratory CQF), `datasketch` (MinHashLSH validation), `transformers` / Sentence-BERT (`all-MiniLM-L6-v2`, `all-mpnet-base-v2` in exploratory CQF only; unused in the submitted model).
- **Catalog Pretraining Datasets:** FineWeb (`HuggingFaceFW/fineweb`, Penedo et al. 2024; tokenizer only in submission), FineMath-4+ (`HuggingFaceTB/finemath`, Ben Allal et al. 2025), CodeParrot-clean (`codeparrot/codeparrot-clean`, Tunstall et al. 2022).
- **Catalog Post-Training Datasets:** GSM8K (Cobbe et al. 2021), MBPP non-test splits (Austin et al. 2021), TinyGSM (Liu et al. 2023), MetaMathQA (Yu et al. 2024), Magicoder OSS-Instruct (Wei et al. 2024), SmolTalk (Ben Allal et al. 2025).
- **AI Assistance:** Declared in Appendix I of [`report/latex-template.pdf`](report/latex-template.pdf). No closed-model APIs or AI-generated synthetic text were used to create, modify, or select training data ($C_{\text{data}} = 0$).
