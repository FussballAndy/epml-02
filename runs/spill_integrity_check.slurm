#!/bin/bash
# Integrity check of all built pretraining sources against the _Spill.clear() stale-read bug
# (scripts/spill_integrity_check.py). CPU only; the l40s partition is used for its 8 cores.
#SBATCH --job-name=spill_integrity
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
python scripts/spill_integrity_check.py --workers 8 --output results/spill_integrity.json
