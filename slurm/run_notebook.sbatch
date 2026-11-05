#!/bin/bash
#SBATCH --job-name=ie7615-nb
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out
# Runs a notebook top to bottom and saves the executed copy next to it as <name>_executed.ipynb:
#   sbatch slurm/run_notebook.sbatch notebooks/01_coco_subset.ipynb
# A specific GPU can be requested with --gres=gpu:a100:1 or gpu:h200:1, at the cost of a longer wait.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nb="$1"
name=$(basename "$nb" .ipynb)
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --ExecutePreprocessor.kernel_name=python3 \
    --output "${name}_executed.ipynb" --output-dir "$(dirname "$nb")" "$nb"
