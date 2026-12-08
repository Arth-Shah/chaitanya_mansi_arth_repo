#!/bin/bash
#SBATCH --job-name=st_sv_train
#SBATCH --partition=rtx6000-fullgpu
#SBATCH --gres=gpu:rtx_pro:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err
##SBATCH --account=faculty1          # remove one '#' and put your account if sbatch asks for one
##SBATCH --time=3-00:00:00           # remove one '#' if the partition needs a time limit (see: sinfo)
#
# Other GPU choices (edit the two lines above):
#   rtx6000-mig : --partition=rtx6000-mig  --gres=gpu:1g.24gb:1   (24 GB, BATCH_SIZE <= 24)
#   h200-fullgpu: --partition=h200-fullgpu --gres=gpu:h200:1      (141 GB)
#
# Submit (from the ST_SV folder):
#   mkdir -p logs
#   sbatch slurm_train.sh                                          # train + evaluate, defaults
#   sbatch --export=ALL,BATCH_SIZE=32 slurm_train.sh               # other batch size
#   sbatch --export=ALL,STAGE=resume,BATCH_SIZE=32 slurm_train.sh  # continue a stopped run
#   sbatch --export=ALL,STAGE=evaluate slurm_train.sh              # evaluation only

cd "$SLURM_SUBMIT_DIR"
module load anaconda3-2025-12-2
# module load cuda-13.0   # clashes with the cuDNN inside PyTorch
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "${ENV:-pytorch}"

export MODEL_TYPE=${MODEL_TYPE:-aasist}
export DISABLE_CUDNN=${DISABLE_CUDNN:-1}   # your cluster needed this (cuDNN version mismatch)
export NUM_WORKERS=${NUM_WORKERS:-${SLURM_CPUS_PER_TASK:-8}}
export PYTHONUNBUFFERED=1
STAGE=${STAGE:-all}            # all | train | resume | evaluate | check

echo "Job $SLURM_JOB_ID on $(hostname) | stage $STAGE | batch ${BATCH_SIZE:-default}"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
python -c "import torch; print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0))"

bash run.sh "$STAGE"
