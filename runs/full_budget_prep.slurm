#!/bin/bash
# Preparation for the full-budget baseline (docs/full_budget_baseline.md), on a small MIG slice:
#   1. build the SFT sources of configs/data/full_budget.json and the fixed RL problems,
#   2. count their tokens as chat_sft renders them (to size the SFT mixture for a fixed number of steps),
#   3. a tiny RL run on the existing sft:d12_math_code_long checkpoint, to check that RL runs and time it.
#   sbatch runs/full_budget_prep.slurm
#SBATCH --job-name=full_budget_prep
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=11G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out

set -e
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
source .venv/bin/activate
python -m scripts.prepare_data --config configs/data/full_budget.json --only gsm8k,mbpp,smoltalk,tinygsm_200k,metamathqa,magicoder
python -m scripts.prepare_data --rl
python -m scripts.sft_token_stats gsm8k mbpp smoltalk tinygsm tinygsm_200k metamathqa magicoder
time python -m scripts.chat_rl --model-tag d12_math_code_long --output-tag rl_smoketest --math-tokens 2e4 --code-tokens 2e4
