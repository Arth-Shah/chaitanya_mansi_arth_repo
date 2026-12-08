#!/usr/bin/env bash
# Submits a SMOKE TEST of every approach x backbone on the GPU cluster, with your real data:
# 20 clips per generator, 1 epoch, train + evaluate; HDBSCAN clustering for ce and pair-rival
# (the fingerprint files are identical in format for every objective; extraction covers the full eval set). Numbers mean nothing;
# it only proves every command runs before you spend GPU-days on full runs.
#
#   bash tests/hpc_smoke.sh                 # AASIST and WIN  (12 training + 4 clustering jobs)
#   MODELS=win bash tests/hpc_smoke.sh      # one backbone
#
# Run it on the login node from the project folder (conda active). Results: exp/smoke3_*/
# Check:  grep -L "DONE" logs/train_*.out   (lists jobs that did NOT finish)
#         grep -h "^EVAL" exp/smoke3_*/results/summary.txt
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
MODELS=${MODELS:-aasist win}
S="MAX_PER_CLASS=20,NUM_EPOCHS=1"

sub() {   # sub <exp-name> <extra settings> [dependency]   -> prints the job id
    local dep=${3:+--dependency=afterok:$3}
    sbatch --parsable $dep --export=ALL,$S,EXP=exp/smoke3_$1,$2 slurm_train.sh
}
clu() {   # clustering after training
    sbatch --parsable --dependency=afterok:$2 --export=ALL,EXP=exp/smoke3_$1,ALGO=hdbscan,CKPTS=best_model slurm_dbscan.sh
}

for m in $MODELS; do
    ce=$(sub ${m}_ce "MODEL_TYPE=$m,OBJECTIVE=ce");                          clu ${m}_ce $ce
    sub ${m}_aam "MODEL_TYPE=$m,OBJECTIVE=aam"
    sub ${m}_pair-random "MODEL_TYPE=$m,OBJECTIVE=pair,MINING=random"
    j=$(sub ${m}_pair-rival "MODEL_TYPE=$m,OBJECTIVE=pair,MINING=rival");    clu ${m}_pair-rival $j
    T=exp/smoke3_${m}_ce/best_model.pth
    sub ${m}_pair-hard "MODEL_TYPE=$m,OBJECTIVE=pair,MINING=hard,TEACHER=$T" $ce
    sub ${m}_pair-directional "MODEL_TYPE=$m,OBJECTIVE=pair,MINING=directional,TEACHER=$T" $ce
    echo "[smoke] $m: 6 training jobs + clustering of ce and pair-rival queued"
done
squeue -u "${USER:-$(whoami)}"
