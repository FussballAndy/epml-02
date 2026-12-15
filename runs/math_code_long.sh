#!/bin/bash
# =============================================================================
# MATH & CODE, LONG: runs/baseline_math_code.sh trained ~2.8x longer to use ~96% of the 3e18 FLOP budget
# (the baseline uses 35%). Same d12 model, tokenizer, 50/30/20 mixture, SFT and evaluation; only more steps
# (2520 -> 7000) and more data shards, so that no source repeats (configs/data/math_code_long.json,
# configs/mixtures/math_code_long.json).
#
#   Pretraining: 7000 steps x 524,288 tokens x 7.74e8 FLOPs/token = 2.84e18 (94.7%)
#   SFT:         ~3.4e16 (1.15%)                                       total ~95.8% of B=3e18
#
# On 1xL40S: pretraining ~6.6 h (the 2520-step run took 142 min), plus data preparation, SFT and evaluation.
#
#   bash runs/math_code_long.sh   |   sbatch runs/math_code_long.slurm
#   NPROC=4 bash runs/math_code_long.sh            # 4 GPUs on one node
#   WANDB_RUN=math_code_long bash runs/math_code_long.sh
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-d12_math_code_long}"       # tag of the base checkpoint
SFT_TAG="${SFT_TAG:-$TAG}"             # tag of the SFT checkpoint
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"     # set to 1 to reuse an existing base checkpoint $TAG (data, tokenizer, pretraining skipped)
mkdir -p "$NANOCHAT_BASE_DIR"

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

if [ -z "$SKIP_PRETRAIN" ]; then
# -----------------------------------------------------------------------------
# Data, built with the standard pipeline (dedup + decontamination + manifests), see configs/data/math_code_long.json:
# pretraining: 7000 steps = 3.67B tokens; the packing crops ~35% of tokens, so we need ~5.6B tokens of documents:
# FineWeb 6 shards (as 'fineweb_6': 'fineweb' stays at the 4 shards the fixed tokenizer requires),
# FineMath 14 shards, CodeParrot all 10 shards.
# SFT: GSM8K-train, MBPP (non-test splits), 21K TinyGSM problems, 46K SmolTalk conversations.
python -m scripts.prepare_data --config configs/data/math_code_long.json

# Tokenizer: the fixed one (BPE, 32K vocab, ~2B characters of fineweb), the same for every team (CPU, free)
python -m scripts.tok_train

# -----------------------------------------------------------------------------
# Pretraining: d12 (110M scaling params), context 1024, ~33 tokens/param (baseline: 12)
$LAUNCH scripts.base_train $SEP \
    --depth=12 --max-seq-len=1024 --window-pattern=L \
    --mixture=configs/mixtures/math_code_long.json \
    --num-iterations=7000 \
    --device-batch-size=32 \
    --model-tag=$TAG --run=$WANDB_RUN

fi

# -----------------------------------------------------------------------------
# SFT: math (GSM8K train, with calculator tool calls), code (MBPP train, ~20K TinyGSM Python solutions),
# and a bit of general chat
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --device-batch-size=32 \
    --val-every=0 --save-every=25 \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Evaluate on the validation suite (greedy decoding) + full budget report
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output results/${SFT_TAG}.json

# Package it like a submission (then fill in submission/data_card.json)
python -m scripts.make_submission --model sft:$SFT_TAG --runner runs/math_code_long.sh --out submission_math_code_long
