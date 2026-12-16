#!/bin/bash
# Slurm wrapper for runs/sft_code_ablation.sh (one variant; its environment variables pass through).
# Submitted by runs/sft_code_ablation_submit.sh.
#SBATCH --job-name=sft_code_ablation
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x-%j.out

set -e
mkdir -p slurm_logs
nvidia-smi
bash runs/sft_code_ablation.sh
