#!/bin/bash
# Near-duplicate contamination check of SFT, RL and pretraining (FineMath, CodeParrot) data against data/val
# (scripts/contamination_check.py, docs/contamination_check.md). CPU only; the l40s partition is used for its 8 cores.
#SBATCH --job-name=contamination
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x-%j.out

set -e
export OMP_NUM_THREADS=1
mkdir -p slurm_logs results
source .venv/bin/activate
python -m scripts.contamination_check --pretrain finemath codeparrot --workers 8 --output results/contamination_check.json
