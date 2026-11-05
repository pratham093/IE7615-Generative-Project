# Sourced by the job scripts. Everything large lives on /scratch, not in the 75 GB home quota.
module load explorer
module load anaconda3/2024.06
export T2I_SCRATCH=/scratch/$USER/ie7615
export PIP_CACHE_DIR=$T2I_SCRATCH/pip-cache
source activate "$T2I_SCRATCH/env"
