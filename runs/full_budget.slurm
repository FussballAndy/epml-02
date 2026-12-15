#!/bin/bash
# Slurm wrapper for runs/full_budget.sh, the full-budget baseline (docs/full_budget_baseline.md). From the repo root:
#   sbatch runs/full_budget.slurm                       # from scratch: ~7 h pretraining + SFT + RL on one L40S
#   TAG=d12_math_code_long SFT_TAG=d12_full_budget SKIP_PRETRAIN=1 sbatch --time=04:00:00 runs/full_budget.slurm
#                                                       # reuse the identical, already-trained base checkpoint
# Every environment variable of full_budget.sh passes through (DATA_CONFIG, PT_MIXTURE, SFT_MIXTURE, PT_ITERS, ...).
# The cs-433 account (QoS "academic") cannot use the h100 partition: one L40S (48GB), at most 8 cores / ~46GB RAM.
#SBATCH --job-name=full_budget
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
bash runs/full_budget.sh
