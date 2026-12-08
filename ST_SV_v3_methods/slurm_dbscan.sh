#!/bin/bash
#SBATCH --job-name=st_sv_cluster
#SBATCH --partition=rtx6000-fullgpu
#SBATCH --gres=gpu:rtx_pro:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --output=logs/cluster_%j.out
#SBATCH --error=logs/cluster_%j.err
##SBATCH --account=faculty1
##SBATCH --time=1-00:00:00
#
# After training: extract fingerprints of a trained run, then cluster them.
#   1) fingerprints for each checkpoint in CKPTS (default: best_model and last = final epoch)
#   2) for each ALGO (default: dbscan AND hdbscan) and each subset (all, flagged, unseen)
#
# Submit from the ST_SV folder:
#   mkdir -p logs && sbatch slurm_dbscan.sh                          # exp/aasist_aam_sel-hdb_ari, both algos
#   sbatch --export=ALL,ALGO=hdbscan slurm_dbscan.sh                  # only HDBSCAN
#   sbatch --export=ALL,ALGO=dbscan slurm_dbscan.sh                   # only DBSCAN
#   sbatch --export=ALL,EXP=../ST_SV/exp/aasist_aam,OUT_TAG=_leaf slurm_dbscan.sh   # an older run
#   sbatch --export=ALL,CKPTS="best_model checkpoint/epoch_20" slurm_dbscan.sh

cd "$SLURM_SUBMIT_DIR"
module load anaconda3-2025-12-2
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "${ENV:-pytorch}"
export PYTHONUNBUFFERED=1 DISABLE_CUDNN=${DISABLE_CUDNN:-1}
set -euo pipefail

# same data paths as run.sh (reads its "EDIT YOUR PATHS HERE" block)
eval "$(sed -n '/EDIT YOUR PATHS HERE/,/^# =====/p' run.sh)"
EXP=${EXP:-exp/aasist_aam_sel-hdb_ari}
ALGO=${ALGO:-dbscan hdbscan}
CKPTS=${CKPTS:-best_model last}
SUBSETS=${SUBSETS:-all flagged unseen}
CAP=${MAX_PER_CLASS:-300}     # balances eval (Bark has 7200 clips, most systems 300)
OUT_TAG=${OUT_TAG:-}          # e.g. OUT_TAG=_v2 writes cluster_hdbscan_all_v2 (keeps older reports)

[[ -f $EXP/config.json ]] || { echo "[ERROR] $EXP/config.json not found: train first (slurm_train.sh)"; exit 1; }
paths=(--train_dir "$TRAIN_DIR" --train_csv "$TRAIN_CSV" --dev_dir "$DEV_DIR" --dev_csv "$DEV_CSV"
       --eval_dir "$EVAL_DIR" --eval_csv "$EVAL_CSV")

for ckpt in $CKPTS; do
    tag=$(basename "$ckpt")
    [[ -f $EXP/$ckpt.pth ]] || { echo "[SKIP] $EXP/$ckpt.pth not found"; continue; }
    # info.json is written last, so it only exists if a previous extraction really finished
    [[ -f $EXP/embeddings/$tag/info.json ]] || \
        python extract_embeddings.py --out_folder "$EXP" --model_path "$EXP/$ckpt.pth" --tag "$tag" \
            --num_workers "${SLURM_CPUS_PER_TASK:-8}" "${paths[@]}"
    for algo in $ALGO; do
        for subset in $SUBSETS; do
            python cluster_dbscan.py --emb_dir "$EXP/embeddings/$tag" --algo "$algo" --subset "$subset" \
                --max_per_class "$CAP" --plot --out "$EXP/embeddings/$tag/cluster_${algo}_${subset}${OUT_TAG}"
        done
    done
done

echo; echo "================ SUMMARY ================"
for f in "$EXP"/embeddings/*/cluster_*/report.txt; do
    echo "--- $f"
    grep -E "^(\[none\]|chosen|EVAL)" "$f"
done
