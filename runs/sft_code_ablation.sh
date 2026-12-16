#!/bin/bash
# =============================================================================
# SFT-code and RL-domain ablations on the FULL-BUDGET base model (docs/sft_code_rl_ablation.md).
# A separate runner on purpose: runs/full_budget.sh stays unchanged while other jobs execute it.
#
# Every variant starts from the same pretrained checkpoint (base:d12_math_code_long, the base of the full-budget SFT model, 2.840e18 FLOPs) and changes ONE stage:
#   SFT variant: SFT_TAG + SFT_MIXTURE   -> fixed 200 SFT steps (8.11e16 FLOPs), then evaluation (outputs saved)
#   RL variant:  SKIP_SFT=1, RL_TAG, RL_MATH_TOKENS, RL_CODE_TOKENS -> RL from sft:$SFT_TAG, then evaluation
# The data (magicoder_fit) is built beforehand by the prep job (runs/sft_code_ablation_submit.sh), not here, so that
# concurrent jobs never build the same source.
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
WANDB_RUN="${WANDB_RUN:-dummy}"
# base checkpoint (never retrained here). The full-budget SFT model was trained from base:d12_math_code_long (same
# pretraining data and 7,000 steps; runs/full_budget.slurm), there is no base checkpoint tagged d12_full_budget.
TAG="${TAG:-d12_math_code_long}"
SFT_TAG="${SFT_TAG:-d12_full_budget}"
SFT_MIXTURE="${SFT_MIXTURE:-}"
SKIP_SFT="${SKIP_SFT:-}"
RL_MATH_TOKENS="${RL_MATH_TOKENS:-0}"
RL_CODE_TOKENS="${RL_CODE_TOKENS:-0}"
RL_TAG="${RL_TAG:-}"
mkdir -p results/outputs
source .venv/bin/activate

if [ -z "$SKIP_SFT" ]; then
    [ -n "$SFT_MIXTURE" ] && [ "$SFT_TAG" != "d12_full_budget" ] || { echo "SFT variant needs SFT_MIXTURE and a new SFT_TAG"; exit 1; }
    python -m scripts.chat_sft --model-tag="$TAG" --output-tag="$SFT_TAG" --mixture="$SFT_MIXTURE" \
        --num-iterations=200 --device-batch-size=32 --val-every=0 --save-every=50 --run="$WANDB_RUN"
    python -m scripts.evaluate --model "sft:$SFT_TAG" --output "results/${SFT_TAG}_sft.json" \
        --save-outputs "results/outputs/${SFT_TAG}_sft.jsonl"
fi

if [ "$RL_MATH_TOKENS" != "0" ] || [ "$RL_CODE_TOKENS" != "0" ]; then
    [ -n "$RL_TAG" ] && [ "$RL_TAG" != "d12_full_budget" ] || { echo "RL variant needs a new RL_TAG"; exit 1; }
    python -m scripts.chat_rl --model-tag="$SFT_TAG" --output-tag="$RL_TAG" \
        --math-tokens="$RL_MATH_TOKENS" --code-tokens="$RL_CODE_TOKENS" --run="$WANDB_RUN"
    python -m scripts.evaluate --model "rl:$RL_TAG" --output "results/${RL_TAG}_rl.json" \
        --save-outputs "results/outputs/${RL_TAG}_rl.jsonl"
fi
