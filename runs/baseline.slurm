#!/bin/bash
# Slurm wrapper for runs/baseline.sh (1 GPU). Submit from the repo root:
#   sbatch runs/baseline.slurm
# The cs-433 account (QoS "academic") cannot use the h100 partition, so this runs on one L40S (48GB),
# which allows at most 8 cores and ~46GB RAM per GPU.
# Env vars of baseline.sh pass through, e.g.  WANDB_RUN=baseline sbatch runs/baseline.slurm
#SBATCH --job-name=baseline
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/%x-%j.out

set -e
mkdir -p slurm_logs
nvidia-smi
bash runs/baseline.sh
