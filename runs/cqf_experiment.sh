#!/bin/bash
# CQF experiment (docs/cqf_experiment.md), submitted as ONE chain of Slurm jobs, from the repo root:
#   bash runs/cqf_experiment.sh
#  1. runs/cqf_prep.slurm: classifiers, scores, filtered sources
#  2. after it: one d8 run per arm, the recipe of the mixture study (configs/mixture_study.json) with only the
#     FineWeb half changed. The unfiltered baseline is that study's point A (d8_mix_A): it is submitted here only if
#     it has neither a result nor a job in the queue. In a separate clone, copy results/d8_mix_A_sft.json there first
#  3. after all runs (also if some failed): bpb on fixed validation sets, and the result table
# DRY_RUN=1 prints the sbatch commands instead of submitting them.
set -e
mkdir -p slurm_logs results
ARMS="minilm256_k50 minilm256_k25 minilm256_k10 hash_k25"
submit() {
    if [ -n "$DRY_RUN" ]; then echo "sbatch $*" >&2; echo "0"; else sbatch --parsable "$@"; fi
}
if [ ! -f results/d8_mix_A_sft.json ] && [ -d "${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}/base_checkpoints/d8_mix_A" ]; then
    echo "d8_mix_A is already trained (or training), but results/d8_mix_A_sft.json is not in this checkout. Copy it from the"
    echo "checkout of the mixture study once that run has finished; rerunning would overwrite the study's checkpoint."
    exit 1
fi
RECIPE="DEPTH=8,PT_ITERS=1920,PT_BATCH=256,SFT_ITERS=200,SFT_BATCH=512,RL_TOKENS=0,PACKAGE=0"

PREP=$(submit runs/cqf_prep.slurm)
echo "prep: job $PREP"

IDS=(); MODELS=(base:d8_mix_A)
for A in $ARMS; do
    ID=$(submit --job-name=cqf_$A --time=03:00:00 --dependency=afterok:$PREP \
        --export=ALL,$RECIPE,TAG=d8_cqf_$A,DATA_CONFIG=configs/data/cqf.json,PT_MIXTURE=configs/mixtures/cqf_$A.json \
        runs/full_budget.slurm)
    IDS+=($ID); MODELS+=(base:d8_cqf_$A)
    echo "arm $A: job $ID"
done

# the baseline: reuse the mixture study's result, else wait for its queued job, else run it
BASE_JOB=""
if [ -f results/d8_mix_A_sft.json ]; then
    echo "baseline d8_mix_A: result exists, reused"
else
    BASE_JOB=$(squeue -h -u "$USER" -n mix_A -o %i 2>/dev/null | head -1 || true)
    if [ -n "$BASE_JOB" ]; then
        echo "baseline d8_mix_A: waiting for queued job $BASE_JOB (its result must land in THIS checkout's results/)"
    else
        BASE_JOB=$(submit --job-name=mix_A --time=03:00:00 --dependency=afterok:$PREP \
            --export=ALL,$RECIPE,TAG=d8_mix_A,PT_MIXTURE=configs/mixtures/mix_A.json runs/full_budget.slurm)
        echo "baseline d8_mix_A: job $BASE_JOB"
    fi
    IDS+=($BASE_JOB)
fi

DEP=$(IFS=:; echo "${IDS[*]}")
AN=$(submit --job-name=cqf_analysis --dependency=afterany:$DEP --partition=mig24gb --gres=gpu:1 \
    --cpus-per-task=2 --mem=11G --time=01:00:00 --account=cs-433 --mail-type=END,FAIL --output=slurm_logs/%x-%j.out \
    --wrap="set -e; source .venv/bin/activate && python -m scripts.base_bpb --models ${MODELS[*]} \
            --sources fineweb_6 finemath codeparrot --output results/cqf_bpb.json && python -m scripts.cqf report")
echo "bpb and result table (after all runs): job $AN -> results/cqf_report.md"
