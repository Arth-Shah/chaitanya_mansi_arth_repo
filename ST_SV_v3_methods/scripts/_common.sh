# Shared helpers for scripts/approach*.sh (sourced, not run directly).
#
# Arguments of every approach script:   <aasist|win|both> [seed]
# Environment (optional):
#   SMOKE=1      1 epoch, 20 clips per generator, folders exp/smoke_* (quick check, numbers mean nothing)
#   ALGO="hdbscan dbscan"   clustering algorithms (default hdbscan)
#   FORCE=1      submit again even if the run already finished / is queued
#   DRY=1        only print the sbatch commands
#
# A run is never trained twice by accident: each run folder gets a .jobid file when it is submitted.
#   run finished (results/summary.json exists)  -> skipped
#   its job is still queued or running          -> reused (later jobs wait for it)
#   otherwise (never submitted, failed, cancelled) -> submitted
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p logs

MODEL_ARG=${1:-}
case "$MODEL_ARG" in
    aasist|win) MODELS=$MODEL_ARG ;;
    both)       MODELS="aasist win" ;;
    *) echo "usage: bash $0 <aasist|win|both> [seed]   (see the header of the script)"; exit 1 ;;
esac
SEED=${SEED_ARG:-688}
SMOKE=${SMOKE:-0}
ALGO=${ALGO:-hdbscan}
FORCE=${FORCE:-0}
DRY=${DRY:-0}
TAG=""; [[ $SEED != 688 ]] && TAG="_s$SEED"
VERB=submitted; [[ $DRY == 1 ]] && VERB="dry-run, not submitted"
PRE=""; BASE="SEED=$SEED"
if [[ $SMOKE == 1 ]]; then PRE="smoke_"; BASE="$BASE,MAX_PER_CLASS=20,NUM_EPOCHS=1"; fi

exp_of() { echo "exp/${PRE}$1_$2${TAG}_sel-hdb_ari"; }      # exp_of <model> <name>

_sbatch() {   # _sbatch <dependency-id or ""> <export> <script>  -> job id
    local dep=${1:+--dependency=afterok:$1}
    if [[ $DRY == 1 ]]; then
        echo "  sbatch $dep --export=ALL,$2 $3" >&2; echo "DRY"
    else
        local id; id=$(sbatch --parsable $dep --export=ALL,"$2" "$3"); echo "${id%%;*}"
    fi
}

_alive() { [[ -n $1 && $1 != DRY ]] && squeue -h -j "$1" 2>/dev/null | grep -q .; }

# train_run <model> <name> <settings> [dependency]  -> prints the job id to wait for ("" = finished)
train_run() {
    local m=$1 name=$2 set=$3 dep=${4:-} exp; exp=$(exp_of "$1" "$2")
    if [[ $FORCE != 1 && -f $exp/results/summary.json ]]; then
        echo "[skip] $exp is finished (results/summary.json exists)" >&2; echo ""; return
    fi
    if [[ $FORCE != 1 && -f $exp/.jobid ]] && _alive "$(cat "$exp/.jobid")"; then
        echo "[wait] $exp is already queued/running as job $(cat "$exp/.jobid")" >&2; cat "$exp/.jobid"; return
    fi
    local id; id=$(_sbatch "$dep" "MODEL_TYPE=$m,$BASE,EXP=$exp,$set" slurm_train.sh)
    [[ $DRY == 1 ]] || { mkdir -p "$exp"; echo "$id" > "$exp/.jobid"; }
    echo "[$VERB] train   $exp   job $id${dep:+ (after $dep)}" >&2
    echo "$id"
}

# cluster_run <model> <name> <training job id or "">
cluster_run() {
    local exp; exp=$(exp_of "$1" "$2")
    local first=${ALGO%% *}
    if [[ $FORCE != 1 && -f $exp/embeddings/best_model/cluster_${first}_unseen/report.txt ]]; then
        echo "[skip] $exp clustering exists" >&2; return
    fi
    if [[ $FORCE != 1 && -f $exp/.clujobid ]] && _alive "$(cat "$exp/.clujobid")"; then
        echo "[wait] $exp clustering already queued/running as job $(cat "$exp/.clujobid")" >&2; return
    fi
    local id; id=$(_sbatch "$3" "EXP=$exp,ALGO=$ALGO" slurm_dbscan.sh)
    [[ $DRY == 1 ]] || { mkdir -p "$exp"; echo "$id" > "$exp/.clujobid"; }
    echo "[$VERB] cluster $exp   job $id${3:+ (after $3)}" >&2
}

footer() {
    [[ $DRY == 1 ]] && { echo "(dry run: nothing submitted)"; return; }
    echo; echo "Watch:   squeue -u \$USER     |   EXP=<folder above> bash status.sh"
}
