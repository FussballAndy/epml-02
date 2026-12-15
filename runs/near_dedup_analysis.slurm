#!/bin/bash
# Near-duplicate analysis (MinHash + LSH) of the pretraining sources of the full-budget baseline.
# CPU work only, no training budget; decisions in docs/near_dedup_analysis.md. From the repo root:
#   sbatch runs/near_dedup_analysis.slurm
# There is no CPU partition: one L40S slot gives the most cores per job (8, ~46GB RAM). ~1.5 h expected.
#SBATCH --job-name=near_dedup
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=05:00:00
#SBATCH --output=slurm_logs/%x-%j.out

set -e
mkdir -p slurm_logs results
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
uv sync --extra gpu
source .venv/bin/activate
python -m scripts.near_dedup_analysis --self-test
python -m scripts.near_dedup_analysis fineweb_6 finemath codeparrot --output results/near_dedup.json
