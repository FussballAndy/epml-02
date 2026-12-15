#!/bin/bash
# Transfer check of the mixture study (docs/mixture_study.md): the mixture chosen by scripts/mixture_fit.py at d8
# (configs/mixtures/mixture_best.json, written by the analysis job right before this one starts) is trained at
# d12 proxy scale, the setting of the existing d12 baseline run d12_fb_proxy (score 22.3). Submitted by
# runs/mixture_study.sh with a dependency on the analysis job.
#SBATCH --job-name=mix_transfer_d12
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=05:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --output=slurm_logs/%x-%j.out

set -e
mkdir -p slurm_logs
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
cat configs/mixtures/mixture_best.json
if python3 -c "import json,sys; sys.exit(0 if json.load(open('results/mixture_fit.json'))['chosen']['same_as_anchor'] else 1)"; then
    echo "The chosen mixture is the baseline mixture A: its d12 result exists already (d12_fb_proxy). Nothing to run."
    exit 0
fi
DEPTH=12 PT_ITERS=2520 RL_TOKENS=0 PACKAGE=0 TAG=d12_mix_best_proxy \
    PT_MIXTURE=configs/mixtures/mixture_best.json bash runs/full_budget.sh
source .venv/bin/activate
python -m scripts.base_bpb --models base:d12_fb_proxy base:d12_mix_best_proxy \
    --sources fineweb_6 finemath codeparrot --output results/mixture_transfer_bpb.json
python3 - <<'EOF'
import json
a = json.load(open("results/d12_fb_proxy_sft.json"))["summary"]; b = json.load(open("results/d12_mix_best_proxy_sft.json"))["summary"]
print(f"d12 transfer: baseline mixture {100*a['final_score']:.1f} -> chosen mixture {100*b['final_score']:.1f} "
      f"(delta {100*(b['final_score']-a['final_score']):+.1f}; significant only beyond ~3 points)")
for k in a["subsets"]:
    print(f"  {k:<20} {100*a['subsets'][k]['accuracy']:5.1f} -> {100*b['subsets'][k]['accuracy']:5.1f}")
EOF
