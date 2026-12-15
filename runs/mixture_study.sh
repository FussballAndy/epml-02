#!/bin/bash
# Pretraining mixture study (docs/mixture_study.md), submitted as ONE chain of Slurm jobs, from the repo root:
#   bash runs/mixture_study.sh
#  1. one d8 run per point of configs/mixture_study.json (A + M1-M7); the per-user GPU limit (4) makes Slurm run
#     them in two waves by itself
#  2. analysis, after ALL runs have ended (also if some failed): bpb of every base model on the same validation
#     sets, then scripts/mixture_fit.py, which writes the chosen mixture to configs/mixtures/mixture_best.json
#  3. d12 transfer run of the chosen mixture, after the analysis succeeded (runs/mixture_transfer.slurm)
# Steps 2 and 3 send an e-mail at their end (Slurm --mail-type).
set -e
mkdir -p slurm_logs results configs/mixtures
STUDY=configs/mixture_study.json

# the mixture file of every point
python3 - "$STUDY" <<'EOF'
import json, sys
s = json.load(open(sys.argv[1]))
for name, w in s["points"].items():
    json.dump({"comment": f"Mixture study point {name} (configs/mixture_study.json)",
               "sources": {src: v for src, v in zip(s["sources"], w) if v > 0}},
              open(f"configs/mixtures/mix_{name}.json", "w"), indent=1)
EOF
read DEPTH PT_ITERS PT_BATCH SFT_ITERS SFT_BATCH RL PREFIX POINTS < <(python3 -c "
import json; s = json.load(open('$STUDY')); r = s['run']
print(r['depth'], r['pt_iters'], r['pt_batch'], r['sft_iters'], r['sft_batch'], r['rl_tokens'], s['tag_prefix'], ','.join(s['points']))")

IDS=(); MODELS=()
for P in ${POINTS//,/ }; do
    ID=$(sbatch --parsable --job-name=mix_$P --time=03:00:00 \
        --export=ALL,DEPTH=$DEPTH,PT_ITERS=$PT_ITERS,PT_BATCH=$PT_BATCH,SFT_ITERS=$SFT_ITERS,SFT_BATCH=$SFT_BATCH,RL_TOKENS=$RL,PACKAGE=0,TAG=${PREFIX}$P,PT_MIXTURE=configs/mixtures/mix_$P.json \
        runs/full_budget.slurm)
    IDS+=($ID); MODELS+=(base:${PREFIX}$P)
    echo "point $P: job $ID"
done
DEP=$(IFS=:; echo "${IDS[*]}")

AN=$(sbatch --parsable --job-name=mix_analysis --dependency=afterany:$DEP --partition=mig24gb --gres=gpu:1 \
    --cpus-per-task=2 --mem=11G --time=01:00:00 --account=cs-433 --mail-type=END,FAIL --output=slurm_logs/%x-%j.out \
    --wrap="set -e; source .venv/bin/activate && python -m scripts.base_bpb --models ${MODELS[*]} \
            --sources fineweb_6 finemath codeparrot --output results/mixture_study_bpb.json \
            && python -m scripts.mixture_fit --study $STUDY --bpb results/mixture_study_bpb.json")
echo "analysis (after all points): job $AN"
TR=$(sbatch --parsable --dependency=afterok:$AN runs/mixture_transfer.slurm)
echo "d12 transfer (after the analysis): job $TR"
