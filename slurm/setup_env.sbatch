#!/bin/bash
#SBATCH -J depmap-env
#SBATCH -p ice-cpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -t 01:30:00
#SBATCH -o slurm/logs/%x-%j.out
# Create the project conda env on scratch (one-off). Usage: sbatch slurm/setup_env.sbatch
set -euo pipefail
module load miniforge
ENV=$HOME/scratch/conda-envs/depmap
# keep package caches off the small home quota
export CONDA_PKGS_DIRS=$HOME/scratch/conda-pkgs
export PIP_CACHE_DIR=$HOME/scratch/pip-cache
mamba env create -f environment.yml -p "$ENV" --yes
"$ENV/bin/python" -c "import pandas, pyarrow, sklearn, torch; print('pandas', pandas.__version__, '| pyarrow', pyarrow.__version__, '| torch', torch.__version__)"
