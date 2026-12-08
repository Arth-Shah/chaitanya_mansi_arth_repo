#!/usr/bin/env bash
# One-time setup on the LOGIN (master) node, which has internet:  bash setup_env.sh
set -euo pipefail
module load anaconda3-2025-12-2
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh

ENV=${ENV:-aasist}
if ! conda env list | grep -qE "^$ENV\s"; then
    conda create -y -n "$ENV" python=3.11
fi
conda activate "$ENV"

# CUDA 12.8 build of PyTorch: runs on both the RTX PRO 6000 Blackwell (needs CUDA >= 12.8)
# and the H200. The old requirements.txt pins torch 2.5.1 (CUDA 12.4), which has NO
# kernels for Blackwell GPUs ("no kernel image is available"), so do not use it here.
pip install --upgrade pip
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements_aasist.txt

python -c "import torch, soundfile, sklearn, pandas, scipy; print('torch', torch.__version__, '| CUDA build', torch.version.cuda); print('arch list', torch.cuda.get_arch_list() if torch.cuda.is_available() else '(no GPU on login node - normal)')"
echo "[OK] environment '$ENV' ready"
