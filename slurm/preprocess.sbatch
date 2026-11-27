#!/bin/bash
#SBATCH -J depmap-preprocess
#SBATCH -p ice-cpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH -t 00:45:00
#SBATCH -o slurm/logs/%x-%j.out
# Raw DepMap CSVs -> data/processed/*.parquet + summary.json.
# Usage (from repo root): sbatch slurm/preprocess.sbatch
set -euo pipefail
PY=$HOME/scratch/conda-envs/depmap/bin/python
cd "$SLURM_SUBMIT_DIR"
$PY -m pytest -q tests/test_data.py
$PY -m src.data --raw data/raw --out data/processed
