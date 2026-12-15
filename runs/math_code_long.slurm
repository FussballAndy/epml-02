#!/bin/bash
# Slurm wrapper for runs/math_code_long.sh (1 GPU). Submit from the repo root:
#   sbatch runs/math_code_long.slurm
# The cs-433 account (QoS "academic") cannot use the h100 partition, so this runs on one L40S (48GB),
# which allows at most 8 cores and ~46GB RAM per GPU. Pretraining alone takes ~6.6 h there.
# Env vars of math_code_long.sh pass through, e.g.  WANDB_RUN=math_code_long sbatch runs/math_code_long.slurm
#SBATCH --job-name=math_code_long
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=10:00:00
#SBATCH --output=slurm_logs/%x-%j.out

set -e
mkdir -p slurm_logs
nvidia-smi
bash runs/math_code_long.sh
