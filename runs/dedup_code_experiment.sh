#!/bin/bash
# CodeParrot near-dedup experiment (docs/dedup_code_experiment.md): submits, from the repo root,
#   A  the full-budget baseline recipe at proxy scale (2520 pretraining steps, SFT 200 steps, no RL)
#   B  the same with 'codeparrot' replaced by 'codeparrot_dedup' (the only difference)
#   C  after A and B succeed: val bpb of both base models on the same fixed validation sets
#   bash runs/dedup_code_experiment.sh
set -e
mkdir -p slurm_logs
COMMON="PT_ITERS=2520,RL_TOKENS=0"
A=$(sbatch --parsable --job-name=proxy_baseline --time=05:00:00 \
    --export=ALL,$COMMON,TAG=d12_fb_proxy,OUT=submission_fb_proxy runs/full_budget.slurm)
B=$(sbatch --parsable --job-name=proxy_dedup_code --time=05:00:00 \
    --export=ALL,$COMMON,TAG=d12_dedup_proxy,OUT=submission_dedup_proxy,DATA_CONFIG=configs/data/dedup_code.json,PT_MIXTURE=configs/mixtures/dedup_code.json \
    runs/full_budget.slurm)
C=$(sbatch --parsable --job-name=proxy_bpb --dependency=afterok:$A:$B --partition=mig24gb --gres=gpu:1 \
    --cpus-per-task=2 --mem=11G --time=01:00:00 --account=cs-433 --output=slurm_logs/%x-%j.out \
    --wrap="source .venv/bin/activate && python -m scripts.base_bpb --models base:d12_fb_proxy base:d12_dedup_proxy \
            --sources fineweb_6 finemath codeparrot codeparrot_dedup --output results/dedup_code_bpb.json")
echo "submitted: A (baseline proxy) $A, B (dedup proxy) $B, C (bpb comparison, after A and B) $C"
