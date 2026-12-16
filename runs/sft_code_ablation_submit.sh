#!/bin/bash
# Submits the SFT-code / RL-domain ablation (docs/sft_code_rl_ablation.md) as one Slurm dependency chain:
#   code_errors     (now)    error analysis of the existing full-budget SFT and RL models
#   S1 magfit       SFT      Magicoder without truncated conversations, same token share (magicoder_fit:0.82 ~ magicoder:0.7)
#   S2 codeheavy    SFT      general-Python share 17% -> ~39% (magicoder_fit:2, metamathqa 0.82->0.6, smoltalk 0.33->0.1)
#   R1 math2e7      RL       from sft:d12_full_budget, math 2e7 + code 0 tokens (same RL tokens as the baseline)
#   R2 math1e7      RL       from sft:d12_full_budget, math 1e7 + code 0 tokens (the baseline minus its code half)
#   code_errors     (after all, e-mail) error analysis of every saved output
# Prerequisite (done once, CPU): python -m scripts.prepare_data --config configs/data/sft_code.json  (builds magicoder_fit)
# Variables reach the jobs through the environment (--export=ALL): sbatch --export would split the mixtures at commas.
set -e
cd "$(dirname "$0")/.."
[ -d "$HOME/.cache/nanochat/data/sft/magicoder_fit" ] || { echo "build magicoder_fit first (see above)"; exit 1; }

BASE_SFT="gsm8k:4,metamathqa:0.82,mbpp:8,tinygsm_200k:0.6,smoltalk:0.33"   # the baseline mixture without Magicoder
E0=$(sbatch --parsable runs/code_error_analysis.slurm)

S1=$(SFT_TAG=d12_sft_magfit SFT_MIXTURE="$BASE_SFT,magicoder_fit:0.82" \
     sbatch --parsable --export=ALL --job-name=sft_magfit runs/sft_code_ablation.slurm)
S2=$(SFT_TAG=d12_sft_codeheavy SFT_MIXTURE="gsm8k:4,metamathqa:0.6,mbpp:8,tinygsm_200k:0.6,smoltalk:0.1,magicoder_fit:2" \
     sbatch --parsable --export=ALL --job-name=sft_codeheavy runs/sft_code_ablation.slurm)
R1=$(SKIP_SFT=1 SFT_TAG=d12_full_budget RL_TAG=d12_rl_math2e7 RL_MATH_TOKENS=2e7 RL_CODE_TOKENS=0 \
     sbatch --parsable --export=ALL --job-name=rl_math2e7 runs/sft_code_ablation.slurm)
R2=$(SKIP_SFT=1 SFT_TAG=d12_full_budget RL_TAG=d12_rl_math1e7 RL_MATH_TOKENS=1e7 RL_CODE_TOKENS=0 \
     sbatch --parsable --export=ALL --job-name=rl_math1e7 runs/sft_code_ablation.slurm)

E1=$(sbatch --parsable --dependency=afterany:$E0:$S1:$S2:$R1:$R2 --mail-type=END,FAIL runs/code_error_analysis.slurm)
echo "error analysis $E0 | SFT $S1 $S2 | RL $R1 $R2 | final analysis $E1"
