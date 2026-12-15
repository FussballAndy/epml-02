#!/bin/bash
# =============================================================================
# FULL-BUDGET BASELINE: the reference recipe of our data study. Every stage has a FIXED compute, so that a data
# variant (pretraining mixture, filters, SFT mixture) changes only WHAT the model reads, never how much compute it gets.
# Decisions and their justification: docs/full_budget_baseline.md.
#
#   Model        d12 (the course baseline), unchanged
#   Pretraining  7000 steps x 524,288 tokens = 3.67B tokens   2.840e18  94.67%   web 50% / math 30% / code 20%
#   SFT          200 steps x 524,288 tokens (fixed cap)         8.11e16   2.70%   all math/code catalog SFT sources
#   RL           1e7 math + 1e7 code tokens (fixed pipeline)   ~2.09e16   0.70%
#   Total                                                      ~2.94e18  ~98.1%  of B = 3e18
#
#   bash runs/full_budget.sh  |  sbatch runs/full_budget.slurm  |  NPROC=4 bash runs/full_budget.sh
#
# Knobs (environment variables; the defaults ARE the baseline):
#   DATA_CONFIG, PT_MIXTURE, SFT_MIXTURE   the data: what a data experiment changes
#   PT_ITERS                               pretraining steps; e.g. PT_ITERS=2520 for the small-scale proxy (35% of B)
#   TAG                                    checkpoint tag;  SKIP_PRETRAIN=1 reuses the base checkpoint $TAG
#   RL_TOKENS                              RL math and code tokens each (0 skips RL)
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-d12_full_budget}"         # tag of the base checkpoint
SFT_TAG="${SFT_TAG:-$TAG}"             # tag of the SFT and RL checkpoints
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"     # set to 1 to reuse the base checkpoint $TAG
DATA_CONFIG="${DATA_CONFIG:-configs/data/full_budget.json}"
PT_MIXTURE="${PT_MIXTURE:-configs/mixtures/full_budget.json}"
PT_ITERS="${PT_ITERS:-7000}"
SFT_ITERS="${SFT_ITERS:-200}"
# ~107M tokens (~208 steps at 98% packing) so that the 200-step cap always binds: math 48.5M | code 47.7M | chat 10.9M
SFT_MIXTURE="${SFT_MIXTURE:-gsm8k:4,metamathqa:0.82,mbpp:8,tinygsm_200k:0.6,magicoder:0.7,smoltalk:0.33}"
RL_TOKENS="${RL_TOKENS:-1e7}"
OUT="${OUT:-submission_full_budget}"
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
# Step 5: RL (fixed pipeline and problems), fixed compute: RL_TOKENS math + RL_TOKENS code tokens
FINAL="sft:$SFT_TAG"
if [ "$RL_TOKENS" != "0" ]; then
$LAUNCH scripts.chat_rl $SEP --model-tag="$SFT_TAG" --math-tokens="$RL_TOKENS" --code-tokens="$RL_TOKENS" --run="$WANDB_RUN"
$LAUNCH scripts.evaluate $SEP --model "rl:$SFT_TAG" --output "results/${SFT_TAG}_rl.json"
FINAL="rl:$SFT_TAG"
fi

# -----------------------------------------------------------------------------
# Step 6: packaging (then fill in how_used and notes of the data card)
if [ "$PACKAGE" != "0" ]; then
python -m scripts.make_submission --model "$FINAL" --runner runs/full_budget.sh --out "$OUT"
fi
