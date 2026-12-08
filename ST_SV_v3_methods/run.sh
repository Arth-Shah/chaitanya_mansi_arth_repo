#!/usr/bin/env bash
# ST_SV_v3_methods: source tracing, 4 open-set approaches x AASIST / WIN / REFD. See MANUAL.md.
#   OBJECTIVE=ce    softmax CE (global anchoring)      -> approaches 1 (closed-set + rejection) and 3
#   OBJECTIVE=aam   AAM-softmax (global anchoring + margin, default) -> approach 4 (and 1)
#   OBJECTIVE=pair  pairwise verification, FFCosine + BCE, MINING=random|hard|directional|rival -> 2
#
#   bash run.sh check      # check CSVs and audio files, writes nothing
#   bash run.sh train      # train from scratch
#   bash run.sh resume     # continue an interrupted training from <EXP>/last.pth
#   bash run.sh evaluate   # evaluate <EXP>/best_model.pth on dev / eval / test
#   bash run.sh all        # train + evaluate
#
# Change batch size etc. for one run without editing this file:
#   BATCH_SIZE=8 bash run.sh all
#   BATCH_SIZE=16 EVAL_BATCH_SIZE=64 NUM_EPOCHS=40 bash run.sh train
#
# On the Slurm cluster do NOT run train/evaluate on the login node: use slurm_train.sh (see README).
set -euo pipefail
cd "$(dirname "$0")"

# ============================ EDIT YOUR PATHS HERE ============================
# Each split = a folder with the audio + a CSV that lists the files of that folder.
# (each one can be overridden for a single run, e.g. EVAL_DIR=... EVAL_CSV=... bash run.sh evaluate)
TRAIN_DIR=${TRAIN_DIR:-/home/s202521004/data/raw_audio/train}
TRAIN_CSV=${TRAIN_CSV:-/home/s202521004/data/raw_audio/train_metadata.csv}

DEV_DIR=${DEV_DIR:-/home/s202521004/data/raw_audio/dev}
DEV_CSV=${DEV_CSV:-/home/s202521004/data/raw_audio/dev_metadata.csv}

EVAL_DIR=${EVAL_DIR:-/home/s202521004/data/raw_audio/eval}
EVAL_CSV=${EVAL_CSV:-/home/s202521004/data/raw_audio/eval_metadata.csv}

# Optional 4th set. Leave both empty ("") to skip it.
TEST_DIR=${TEST_DIR:-}
TEST_CSV=${TEST_CSV:-}

# CSV column names: audio file name (relative to the split folder, or a full path) and source system
PATH_COL=filename
SYSTEM_COL=model

# wav2vec2 for REFD: HuggingFace name, or a local folder if the cluster has no internet
W2V2_PATH=facebook/wav2vec2-base
# ==============================================================================

# ----------------------------- settings (can be overridden: NAME=value bash run.sh ...)
MODEL_TYPE=${MODEL_TYPE:-aasist}         # aasist (raw waveform), win (raw waveform, Wavelet-FAN) or refd (wav2vec2)
# OBJECTIVE: ce | aam | pair   (HEAD=softmax|aam from older commands still works)
if [[ -z ${OBJECTIVE:-} ]]; then
    case ${HEAD:-aam} in softmax) OBJECTIVE=ce ;; *) OBJECTIVE=${HEAD:-aam} ;; esac
fi
case $OBJECTIVE in
    ce) HEAD=softmax ;; aam) HEAD=aam ;; pair) HEAD=pair ;;
    *) echo "[ERROR] OBJECTIVE must be ce, aam or pair (got $OBJECTIVE)"; exit 1 ;;
esac
MINING=${MINING:-random}                 # pair only: random | hard | directional | rival
TEACHER=${TEACHER:-}                     # pair only: e.g. exp/aasist_aam_sel-hdb_ari/best_model.pth (hard/directional)
PAIR_K=${PAIR_K:-4}                      # pair only: clips per generator in a batch (BATCH_SIZE / PAIR_K generators)
MIXUP=${MIXUP:-1}                        # ce / aam: 1 = mixup on (as before), 0 = off. Always off for pair
SEED=${SEED:-688}
_OOD_USER=${OOD_METHOD:-}                # evaluate uses the run's own detector unless OOD_METHOD is given
OOD_METHOD=${OOD_METHOD:-knn}            # unseen detector: knn | nsd | msp | maxlogit | energy
KNN_K=${KNN_K:-5}
ENROL_R=${ENROL_R:-1,5}                  # evaluate: claim-based enrolment sizes
ENROL_DRAWS=${ENROL_DRAWS:-5}
MODEL_PATH=${MODEL_PATH:-}               # evaluate: another checkpoint (default <EXP>/best_model.pth)
EMB_DIM=${EMB_DIM:-0}                    # bottleneck size, 0 = none (fingerprint stays 160-dim AASIST / 64-dim WIN)
AAM_MARGIN=${AAM_MARGIN:-0.2}            # angular margin in radians
AAM_SCALE=${AAM_SCALE:-30}
AAM_WARMUP=${AAM_WARMUP:-3}              # epochs for the margin to grow from 0 to AAM_MARGIN
_obj=$OBJECTIVE
if [[ $OBJECTIVE == pair ]]; then _obj="pair-${MINING}"; [[ -n $TEACHER ]] && _obj="${_obj}-teacher"; fi
_suffix=""
[[ $EMB_DIM -gt 0 ]] && _suffix="${_suffix}_e${EMB_DIM}"
[[ $OBJECTIVE != pair && $MIXUP == 0 ]] && _suffix="${_suffix}_nomix"
[[ $SEED != 688 ]] && _suffix="${_suffix}_s${SEED}"
EXP=${EXP:-exp/${MODEL_TYPE}_${_obj}${_suffix}_sel-${SELECT_METRIC:-hdb_ari}}   # all outputs go here
DEFAULT_BS=32                            # same for every model / objective (your full AASIST run used 32)
BATCH_SIZE=${BATCH_SIZE:-$DEFAULT_BS}    # clips per step; mixup doubles it. Lower it on "CUDA out of memory"
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-$((BATCH_SIZE * 2))}
NUM_EPOCHS=${NUM_EPOCHS:-30}
NUM_WORKERS=${NUM_WORKERS:-8}
SELECT_METRIC=${SELECT_METRIC:-hdb_ari}  # hdb_ari | sv_eer | sv_tpr01 | ood_acc | open_set_acc | ood_auroc | ood_eer | known_acc | val_loss
CLUSTER_EVERY=${CLUSTER_EVERY:-1}        # HDBSCAN on dev every N epochs (0 = off)
CLUSTER_PER_CLASS=${CLUSTER_PER_CLASS:-200}
NSD_PER_CLASS=${NSD_PER_CLASS:-200}      # train clips per system used for the per-epoch OOD check
MAX_PER_CLASS=${MAX_PER_CLASS:--1}      # quick test: e.g. MAX_PER_CLASS=20 uses only 20 clips per system
PYTHON=${PYTHON:-python}
# GPU=1 picks a GPU on a normal machine. Under Slurm leave it unset: Slurm assigns the GPU.
if [[ -n ${GPU:-} ]]; then export CUDA_VISIBLE_DEVICES=$GPU; fi

data_args=(--train_dir "$TRAIN_DIR" --train_csv "$TRAIN_CSV" --dev_dir "$DEV_DIR" --dev_csv "$DEV_CSV")
train_args=("${data_args[@]}" --model_type "$MODEL_TYPE" --out_folder "$EXP"
    --head "$HEAD" --mining "$MINING" --pair_k "$PAIR_K" --seed "$SEED" --ood_method "$OOD_METHOD" --knn_k "$KNN_K"
    --emb_dim "$EMB_DIM" --aam_margin "$AAM_MARGIN" --aam_scale "$AAM_SCALE" --aam_warmup "$AAM_WARMUP"
    --path_col "$PATH_COL" --system_col "$SYSTEM_COL" --w2v2_path "$W2V2_PATH"
    --batch_size "$BATCH_SIZE" --eval_batch_size "$EVAL_BATCH_SIZE" --num_epochs "$NUM_EPOCHS"
    --num_workers "$NUM_WORKERS" --select_metric "$SELECT_METRIC" --cluster_every "$CLUSTER_EVERY" --cluster_per_class "$CLUSTER_PER_CLASS" --nsd_train_per_class "$NSD_PER_CLASS" --max_per_class "$MAX_PER_CLASS")
[[ -n $TEACHER ]] && train_args+=(--teacher "$TEACHER")
[[ $MIXUP == 0 ]] && train_args+=(--no-mixup)

check() {
    $PYTHON train.py "${train_args[@]}" --check_only
    for pair in "eval|$EVAL_DIR|$EVAL_CSV" "test|$TEST_DIR|$TEST_CSV"; do
        IFS='|' read -r name dir csv <<< "$pair"
        [[ -z $csv ]] && continue
        $PYTHON - "$csv" "$dir" "$PATH_COL" "$SYSTEM_COL" "$name" <<'EOF'
import sys
from stlib.data import read_split_csv, drop_missing
df, _ = drop_missing(read_split_csv(*sys.argv[1:5]), sys.argv[5])
print(f"[INFO] {sys.argv[5]}: {len(df)} clips, {df['system'].nunique()} systems")
EOF
    done
}
train()    { $PYTHON train.py "${train_args[@]}"; }
resume()   { $PYTHON train.py "${train_args[@]}" --resume; }
evaluate() {
    $PYTHON evaluate.py "${data_args[@]}" --out_folder "$EXP" \
        --eval_dir "$EVAL_DIR" --eval_csv "$EVAL_CSV" --test_dir "$TEST_DIR" --test_csv "$TEST_CSV" \
        --batch_size "$EVAL_BATCH_SIZE" --num_workers "$NUM_WORKERS" \
        --enrol_r "$ENROL_R" --enrol_draws "$ENROL_DRAWS" \
        ${_OOD_USER:+--ood_method "$_OOD_USER"} ${MODEL_PATH:+--model_path "$MODEL_PATH"}
}

echo "[run] model $MODEL_TYPE | objective $OBJECTIVE$([[ $OBJECTIVE == pair ]] && echo " ($MINING${TEACHER:+, teacher $TEACHER})") | emb_dim $EMB_DIM | seed $SEED | detector $OOD_METHOD | select $SELECT_METRIC | batch $BATCH_SIZE | eval batch $EVAL_BATCH_SIZE | epochs $NUM_EPOCHS | out $EXP"
case "${1:-}" in
    check)    check ;;
    train)    train ;;
    resume)   resume ;;
    evaluate) evaluate ;;
    all)      train; evaluate ;;
    *) echo "Usage: bash run.sh {check|train|resume|evaluate|all}"; exit 1 ;;
esac
