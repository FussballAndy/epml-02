#!/bin/bash
# =============================================================================
# runs/experiment.sh: the EXPERIMENT RUNNER of our submission (project description, section 4 item 2 and 5.3.7).
# It rebuilds the submitted model from scratch. Run: NPROC=1 bash runs/experiment.sh  |  sbatch runs/experiment.slurm
# (Until 2026-12-16 this file was called runs/final.sh; job 5342463, which produced the submitted model, ran it
# under that name with identical commands.)
#
# FINAL RECIPE: the full-budget baseline (runs/full_budget.sh, docs/full_budget_baseline.md) with the outcome of our
# data experiments applied. This file is a copy of runs/full_budget.sh; ONLY these lines differ
# (check with: diff runs/full_budget.sh runs/experiment.sh):
#   1. PT_MIXTURE  configs/mixtures/final_m6.json: FineMath 50% / CodeParrot 50%, no web data
#                  (baseline 50/30/20; docs/mixture_study.md section 7)
#   2. RL          math only: 2e7 math + 0 code tokens (baseline 1e7 + 1e7); same RL compute
#                  (docs/sft_code_rl_ablation.md section 7.3)
#   3. TAG / OUT   d12_final / submission_final, so that no baseline checkpoint is overwritten
#   4. --runner    runs/experiment.sh: packaging copies THIS file into the submission as experiment.sh
# Unchanged on purpose: model (d12), pretraining length (7000 steps), data sources, SFT mixture (the SFT code
# ablation did not beat it, docs/sft_code_rl_ablation.md section 7.4), evaluation.
#
#   Model        d12 (the course baseline), unchanged
#   Pretraining  7000 steps x 524,288 tokens = 3.67B tokens   2.840e18  94.67%   math 50% / code 50%
#   SFT          200 steps x 524,288 tokens (fixed cap)         8.11e16   2.70%   all math/code catalog SFT sources
#   RL           2e7 math + 0 code tokens (fixed pipeline)     ~2.10e16   0.70%
#   Total                                                      ~2.94e18  ~98.1%  of B = 3e18
#
#   bash runs/experiment.sh  |  sbatch runs/experiment.slurm
#
# Knobs: as in runs/full_budget.sh, plus RL_MATH_TOKENS and RL_CODE_TOKENS (RL_TOKENS=0 still skips RL).
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-d12_final}"               # tag of the base checkpoint
SFT_TAG="${SFT_TAG:-$TAG}"             # tag of the SFT and RL checkpoints
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"     # set to 1 to reuse the base checkpoint $TAG
DATA_CONFIG="${DATA_CONFIG:-configs/data/full_budget.json}"
PT_MIXTURE="${PT_MIXTURE:-configs/mixtures/final_m6.json}"
PT_ITERS="${PT_ITERS:-7000}"
SFT_ITERS="${SFT_ITERS:-200}"
# ~107M tokens (~208 steps at 98% packing) so that the 200-step cap always binds: math 48.5M | code 47.7M | chat 10.9M
SFT_MIXTURE="${SFT_MIXTURE:-gsm8k:4,metamathqa:0.82,mbpp:8,tinygsm_200k:0.6,magicoder:0.7,smoltalk:0.33}"
RL_TOKENS="${RL_TOKENS:-1e7}"
RL_MATH_TOKENS="${RL_MATH_TOKENS:-2e7}"
RL_CODE_TOKENS="${RL_CODE_TOKENS:-0}"
OUT="${OUT:-submission_final}"
DEPTH="${DEPTH:-12}"                   # model depth (width = 64 x depth)
PT_BATCH="${PT_BATCH:-}"               # pretraining sequences per step (empty: base_train's auto value, 512 for d12)
SFT_BATCH="${SFT_BATCH:-}"             # SFT sequences per step (empty: inherited from pretraining)
PACKAGE="${PACKAGE:-1}"                # 0 skips make_submission (exploration runs)
mkdir -p "$NANOCHAT_BASE_DIR" results

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

# -----------------------------------------------------------------------------
# Step 1: data (no budget). Already-built sources are skipped, so this is cheap on reruns.
python -m scripts.prepare_data --config "$DATA_CONFIG"
python -m scripts.prepare_data --rl

# Step 2: tokenizer (fixed: trains on 'fineweb', 4 shards). It is deterministic, so an existing one is reused:
# this also keeps concurrent jobs on the same NANOCHAT_BASE_DIR from rewriting it while another one reads it.
[ -f "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl" ] && [ -f "$NANOCHAT_BASE_DIR/tokenizer/token_bytes.pt" ] \
    || python -m scripts.tok_train

# -----------------------------------------------------------------------------
# Step 3: pretraining, fixed compute: PT_ITERS steps of 512 x 1024 tokens
if [ -z "$SKIP_PRETRAIN" ]; then
$LAUNCH scripts.base_train $SEP \
    --depth="$DEPTH" --max-seq-len=1024 --window-pattern=L \
    --mixture="$PT_MIXTURE" \
    --num-iterations="$PT_ITERS" ${PT_BATCH:+--batch-size="$PT_BATCH"} \
    --device-batch-size=32 \
    --model-tag="$TAG" --run="$WANDB_RUN"
fi

# -----------------------------------------------------------------------------
# Step 4: SFT, fixed compute: exactly SFT_ITERS steps (the mixture is larger and globally shuffled,
# so the cap reads a proportional random subset of it)
$LAUNCH scripts.chat_sft $SEP \
    --model-tag="$TAG" --output-tag="$SFT_TAG" \
    --mixture="$SFT_MIXTURE" \
    --num-iterations="$SFT_ITERS" ${SFT_BATCH:+--batch-size="$SFT_BATCH"} \
    --device-batch-size=32 \
    --val-every=0 --save-every=50 \
    --run="$WANDB_RUN"
$LAUNCH scripts.evaluate $SEP --model "sft:$SFT_TAG" --output "results/${SFT_TAG}_sft.json"

# -----------------------------------------------------------------------------
# Step 5: RL (fixed pipeline and problems), fixed compute: RL_MATH_TOKENS math + RL_CODE_TOKENS code tokens
FINAL="sft:$SFT_TAG"
if [ "$RL_TOKENS" != "0" ]; then
$LAUNCH scripts.chat_rl $SEP --model-tag="$SFT_TAG" --math-tokens="$RL_MATH_TOKENS" --code-tokens="$RL_CODE_TOKENS" --run="$WANDB_RUN"
$LAUNCH scripts.evaluate $SEP --model "rl:$SFT_TAG" --output "results/${SFT_TAG}_rl.json"
FINAL="rl:$SFT_TAG"
fi

# -----------------------------------------------------------------------------
# Step 6: packaging (then fill in how_used and notes of the data card)
if [ "$PACKAGE" != "0" ]; then
python -m scripts.make_submission --model "$FINAL" --runner runs/experiment.sh --out "$OUT"
fi
