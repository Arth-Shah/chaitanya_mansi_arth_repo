#!/usr/bin/env bash
# End-to-end test of every approach x backbone on CPU with FAKE audio (no GPU, no real data).
# It runs exactly the commands of the manual (run.sh check / all / resume / evaluate and the
# unchanged slurm_dbscan.sh), only with tiny data (10 clips/system) and 1 epoch, so the numbers mean nothing.
#
#   bash tests/cpu_test.sh                    # AASIST and WIN, all objectives  (~1-2 h on 2 CPUs, minutes on a GPU node)
#   MODELS=aasist bash tests/cpu_test.sh      # one backbone only
#
# Everything goes to exp_test/ and /tmp/st_fake (delete them afterwards).
set -euo pipefail
cd "$(dirname "$0")/.."

FAKE=${FAKE:-/tmp/st_fake}
OUT=${OUT:-exp_test}
MODELS=${MODELS:-aasist win}
mkdir -p logs "$OUT"

python tests/make_fake_data.py "$FAKE"
export TRAIN_DIR=$FAKE/train TRAIN_CSV=$FAKE/train_metadata.csv
export DEV_DIR=$FAKE/dev     DEV_CSV=$FAKE/dev_metadata.csv
export EVAL_DIR=$FAKE/eval   EVAL_CSV=$FAKE/eval_metadata.csv
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MAX_PER_CLASS=${MAX_PER_CLASS:-10}
export NUM_EPOCHS=1 NUM_WORKERS=0 CLUSTER_PER_CLASS=16 NSD_PER_CLASS=10 ENROL_DRAWS=2
export SLURM_SUBMIT_DIR=$PWD          # lets slurm_dbscan.sh run outside Slurm (module/conda lines just fail)

ok() { printf '\n[TEST OK] %s\n' "$1"; }

cluster() {   # the unchanged slurm_dbscan.sh, HDBSCAN and DBSCAN, best_model + last
    EXP=$1 ALGO="hdbscan dbscan" bash slurm_dbscan.sh > "$1/cluster.log" 2>&1 \
        || { tail -n 30 "$1/cluster.log"; exit 1; }
    grep -h "^EVAL" "$1"/embeddings/*/cluster_*/report.txt
}

for m in $MODELS; do
    if [[ $m == win ]]; then bs=${WIN_BS:-2}; else bs=${AASIST_BS:-4}; fi   # small batches: fits 8 GB RAM
    export MODEL_TYPE=$m BATCH_SIZE=$bs PAIR_K=2        # pair: 2 clips x (bs/2) generators

    bash run.sh check
    ok "$m check"

    # approaches 1 + 3 (softmax CE) and 4 (AAM)
    for obj in ce aam; do
        OBJECTIVE=$obj EXP=$OUT/${m}_$obj bash run.sh all
        ok "$m $obj train + evaluate"
    done
    OBJECTIVE=aam MIXUP=0 EMB_DIM=8 EXP=$OUT/${m}_aam_e8_nomix bash run.sh all
    ok "$m aam + bottleneck 8 + no mixup"

    # approach 2: pairwise, every mining (hard with a teacher, directional without)
    for mining in random hard directional rival; do
        teacher=""
        [[ $mining == hard ]] && teacher=$OUT/${m}_aam/best_model.pth
        OBJECTIVE=pair MINING=$mining TEACHER=$teacher EXP=$OUT/${m}_pair-$mining bash run.sh all
        ok "$m pair-$mining train + evaluate"
    done
    OBJECTIVE=pair MINING=directional TEACHER=$OUT/${m}_ce/best_model.pth \
        EXP=$OUT/${m}_pair-directional-teacher bash run.sh train
    ok "$m pair-directional with teacher"

    # resume, other checkpoint, other detector
    NUM_EPOCHS=2 OBJECTIVE=pair MINING=rival EXP=$OUT/${m}_pair-rival bash run.sh resume
    [[ $(wc -l < $OUT/${m}_pair-rival/history.csv) == 3 ]] || { echo "resume did not add epoch 2"; exit 1; }
    ok "$m resume"
    OBJECTIVE=ce OOD_METHOD=nsd MODEL_PATH=$OUT/${m}_ce/last.pth EXP=$OUT/${m}_ce bash run.sh evaluate
    [[ -f $OUT/${m}_ce/results_last/summary.txt ]] || { echo "results_last missing"; exit 1; }
    ok "$m evaluate last.pth with nsd"

    # clustering with the unchanged DBSCAN code
    for run in ce aam pair-random pair-rival; do
        cluster "$OUT/${m}_$run"
        ok "$m $run clustering"
    done
done

echo; echo "================ ALL TESTS PASSED ================"
for f in "$OUT"/*/results/summary.txt; do echo "--- $f"; head -2 "$f"; done
