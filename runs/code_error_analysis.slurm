#!/bin/bash
# Code-family error analysis (scripts/code_error_analysis.py). Saves the per-problem outputs of the full-budget
# SFT and RL models (once; they were evaluated before outputs were saved), then classifies the failures of every
# results/outputs/*.jsonl present. Greedy decoding: re-evaluating gives the same outputs as results/d12_full_budget_*.json.
#SBATCH --job-name=code_errors
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=11G
#SBATCH --time=01:30:00
#SBATCH --output=slurm_logs/%x-%j.out

set -e
export OMP_NUM_THREADS=1
mkdir -p slurm_logs results/outputs
source .venv/bin/activate
for SPEC in sft rl; do
    OUT=results/outputs/d12_full_budget_${SPEC}.jsonl
    [ -f "$OUT" ] || python -m scripts.evaluate --model "$SPEC:d12_full_budget" --save-outputs "$OUT" \
        --output "results/outputs/d12_full_budget_${SPEC}_reeval.json"
done
FILES=$(ls results/outputs/*.jsonl)
NAMES=$(for f in $FILES; do basename "$f" .jsonl; done)
python -m scripts.code_error_analysis --outputs $FILES --names $NAMES --output results/code_error_analysis.json
