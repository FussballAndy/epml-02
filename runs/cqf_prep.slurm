#!/bin/bash
# Preparation of the CQF experiment (docs/cqf_experiment.md): everything before the LLM runs. Submitted by
# runs/cqf_experiment.sh; alone, from the repo root:  sbatch runs/cqf_prep.slurm
#   1. base sources (already built ones are skipped), 2. comparison of the classifier tiers on a sample,
#   3. the two classifiers of the LLM runs score all of fineweb_6, 4. data config, 5. the filtered sources.
# The LLM jobs run in parallel and find every source built, so no two jobs build the same source.
#SBATCH --job-name=cqf_prep
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=08:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --output=slurm_logs/%x-%j.out

set -e
mkdir -p slurm_logs results
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
nvidia-smi
uv sync --extra gpu
source .venv/bin/activate
python -m scripts.cqf self-test
python -m scripts.prepare_data --config configs/data/full_budget.json --num-workers 8
python -m scripts.prepare_data --rl --num-workers 8
[ -f "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl" ] && [ -f "$NANOCHAT_BASE_DIR/tokenizer/token_bytes.pt" ] \
    || python -m scripts.tok_train
python -m scripts.cqf analyze
python -m scripts.cqf score --tier hash
python -m scripts.cqf score --tier minilm256
python -m scripts.cqf config
python -m scripts.prepare_data --config configs/data/cqf.json --num-workers 8
