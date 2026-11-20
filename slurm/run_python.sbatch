#!/bin/bash
#SBATCH --job-name=ie7615-py
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%x-%j.out
# Run any script from the repo root on one GPU, for example:
#   sbatch slurm/run_python.sbatch scripts/train.py --variant lora --micro-batch 8
#   sbatch slurm/run_python.sbatch scripts/run_configs.py --group sampler
# Add --gres=gpu:a100:1 or gpu:h200:1 on the sbatch line for a faster card, at the cost of a longer wait.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
python "$@"
