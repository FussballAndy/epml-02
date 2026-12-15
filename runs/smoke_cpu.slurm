#!/bin/bash
# Slurm wrapper for runs/smoke_cpu.sh (~10 minutes). Submit from the repo root:
#   sbatch runs/smoke_cpu.slurm
# There is no CPU-only partition, so this uses the smallest GPU slice (a 12GB MIG of an H100),
# which allows at most 2 cores and ~11.8GB RAM. smoke_cpu.sh sees nvidia-smi and installs the GPU build of PyTorch.
#SBATCH --job-name=smoke_cpu
#SBATCH --account=cs-433
#SBATCH --partition=mig12gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=11G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-%j.out

set -e
mkdir -p slurm_logs
bash runs/smoke_cpu.sh
