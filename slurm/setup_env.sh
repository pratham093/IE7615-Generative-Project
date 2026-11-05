#!/bin/bash
# One-time setup on Explorer. From the repo root, inside a short interactive job:
#   srun --partition=short --cpus-per-task=4 --mem=16G --time=01:00:00 --pty bash
#   bash slurm/setup_env.sh
set -eo pipefail
module load explorer
module load anaconda3/2024.06
T2I_SCRATCH=/scratch/$USER/ie7615
mkdir -p "$T2I_SCRATCH"
conda create -y -p "$T2I_SCRATCH/env" python=3.11
source activate "$T2I_SCRATCH/env"
export PIP_CACHE_DIR=$T2I_SCRATCH/pip-cache
# the CUDA 12.6 build still covers the V100s as well as T4, A100 and H200
pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt jupyterlab nbconvert ipykernel
python -m ipykernel install --user --name ie7615 --display-name "IE7615 (scratch env)"
python -c "import torch, diffusers, transformers; print(torch.__version__, diffusers.__version__, transformers.__version__)"
