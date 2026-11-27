#!/bin/bash
#SBATCH -J depmap-exp
#SBATCH -p ice-cpu
#SBATCH -N 1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o slurm/logs/%x-%A_%a.out
# Run one experiment config.
#   Whole config in one job:   sbatch slurm/run_experiment.sbatch configs/X.yaml
#   One split per array task:  N=$(python -m src.run_experiment configs/X.yaml --n-tasks)
#                              sbatch --array=0-$((N-1)) slurm/run_experiment.sbatch configs/X.yaml
#   then aggregate:            sbatch --dependency=afterok:<jobid> slurm/run_experiment.sbatch configs/X.yaml --aggregate
# Override resources on the command line, e.g. sbatch -c 24 -t 08:00:00 ...
set -euo pipefail
CONFIG=${1:?usage: sbatch slurm/run_experiment.sbatch configs/X.yaml [--aggregate]}
shift || true
PY=$HOME/scratch/conda-envs/depmap/bin/python
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
echo "config=$CONFIG task=${SLURM_ARRAY_TASK_ID:-none} cpus=${SLURM_CPUS_PER_TASK:-?} host=$(hostname)"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    $PY -m src.run_experiment "$CONFIG" --task-id "$SLURM_ARRAY_TASK_ID"
else
    $PY -m src.run_experiment "$CONFIG" "$@"
fi
