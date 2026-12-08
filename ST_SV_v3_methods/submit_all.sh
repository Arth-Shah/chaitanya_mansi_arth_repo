#!/usr/bin/env bash
# Queue the FULL experiment matrix (30 epochs each) for one or both backbones, with the right order:
#   ce, aam, pair-random, pair-rival            start at once
#   pair-hard, pair-directional (TEACHER = ce)  start when the ce job of the same backbone has finished
#   HDBSCAN clustering (slurm_dbscan.sh)        starts after each training job (train + evaluate) succeeded
#
#   DRY=1 bash submit_all.sh                     # only PRINT the sbatch commands (do this first)
#   bash submit_all.sh                           # AASIST and WIN, seed 688
#   MODELS=win bash submit_all.sh                # one backbone
#   MODELS=aasist SKIP=aam bash submit_all.sh    # e.g. you already have the AASIST-AAM run (v2, linked)
#   SEED=1 bash submit_all.sh                    # another seed (folders get _s1)
#   ALGO="hdbscan dbscan" bash submit_all.sh     # also DBSCAN in the clustering jobs
#
# Run on the login node from this folder (conda active, mkdir -p logs done). Job ids -> logs/submitted_<date>.txt
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
MODELS=${MODELS:-aasist win}
SEED=${SEED:-688}
SKIP=" ${SKIP:-} "
ALGO=${ALGO:-hdbscan}
DRY=${DRY:-0}
tag=""; [[ $SEED != 688 ]] && tag="_s$SEED"
list=logs/submitted_$(date +%Y%m%d_%H%M).txt

submit() {   # submit <script> <dependency job id or ""> <export string>  -> prints job id
    local dep=${2:+--dependency=afterok:$2}
    if [[ $DRY == 1 ]]; then
        echo "sbatch $dep --export=ALL,$3 $1" >&2
        echo "DRY$RANDOM"
    else
        sbatch --parsable $dep --export=ALL,$3 "$1"
    fi
}

run() {      # run <model> <name> <settings> [dependency]
    local m=$1 name=$2 set=$3 dep=${4:-}
    local exp=exp/${m}_${name}${tag}_sel-hdb_ari
    local tr cl
    tr=$(submit slurm_train.sh "$dep" "MODEL_TYPE=$m,SEED=$SEED,EXP=$exp,$set")
    cl=$(submit slurm_dbscan.sh "$tr" "EXP=$exp,ALGO=$ALGO")
    printf '%-10s %-16s train %-10s cluster %-10s %s\n' "$m" "$name" "$tr" "$cl" "$exp" | tee -a "$list" >&2
    echo "$tr"
}

for m in $MODELS; do
    ce=""
    [[ $SKIP == *" ce "* ]] || ce=$(run "$m" ce "OBJECTIVE=ce" | tail -1)
    [[ $SKIP == *" aam "* ]] || run "$m" aam "OBJECTIVE=aam" > /dev/null
    [[ $SKIP == *" pair-random "* ]] || run "$m" pair-random "OBJECTIVE=pair,MINING=random" > /dev/null
    [[ $SKIP == *" pair-rival "* ]] || run "$m" pair-rival "OBJECTIVE=pair,MINING=rival" > /dev/null
    T=exp/${m}_ce${tag}_sel-hdb_ari/best_model.pth
    [[ $SKIP == *" pair-hard "* ]] || \
        run "$m" pair-hard-teacher "OBJECTIVE=pair,MINING=hard,TEACHER=$T" "$ce" > /dev/null
    [[ $SKIP == *" pair-directional "* ]] || \
        run "$m" pair-directional-teacher "OBJECTIVE=pair,MINING=directional,TEACHER=$T" "$ce" > /dev/null
done
[[ $DRY == 1 ]] && echo "(dry run: nothing submitted)" || { echo "job list: $list"; squeue -u "${USER:-$(whoami)}"; }
