#!/bin/bash
# Slurm wrapper for runs/experiment.sh, our experiment runner = the final recipe (full-budget baseline + mixture M6 +
# math-only RL). Was runs/final.slurm until 2026-12-16.
# From the repo root:  sbatch runs/experiment.slurm      (~7.5 h on one L40S: pretraining, SFT, RL, packaging)
#SBATCH --job-name=final
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=14:00:00
#SBATCH --output=slurm_logs/%x-%j.out

set -e
mkdir -p slurm_logs
nvidia-smi
bash runs/experiment.sh
