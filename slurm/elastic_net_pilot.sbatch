#!/bin/bash
#SBATCH --job-name=enet-pilot
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=enet-pilot-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${DEPMAP_ENV:-$HOME/scratch/conda-envs/depmap}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
python -m src.run_elastic_net_pilot \
  --output "results/elastic_net_pilot_${SLURM_JOB_ID}" "$@"
