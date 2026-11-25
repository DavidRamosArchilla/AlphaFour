#!/bin/bash
# One self-contained AlphaZero run on one GPU (continuous self-play + training in one process).
# Usage: sbatch [--time=..] [--partition=..] scripts/slurm/single_gpu.sbatch <config.yaml> <run_dir> [key=value ...]
# The job checkpoints when SLURM signals the walltime (USR1, 10 min before) and resubmits itself
# (up to AF_MAX_CHAIN times) until run.minutes is reached.
#SBATCH --job-name=af-run
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --signal=USR1@600
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
CONFIG=$1; RUN_DIR=$2; shift 2
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh
mkdir -p logs "$RUN_DIR"
THREADS=$(( ${SLURM_CPUS_PER_TASK:-16} - 2 ))
echo "[job $SLURM_JOB_ID] $(hostname) gpu=$CUDA_VISIBLE_DEVICES config=$CONFIG run=$RUN_DIR chain=${AF_CHAIN:-0}"
srun --kill-on-bad-exit=1 python -m alphafour.run_local --config "$CONFIG" --run-dir "$RUN_DIR" selfplay.threads=$THREADS "$@"
CODE=$?
echo "[job $SLURM_JOB_ID] exit code $CODE"
if [ "$CODE" -eq 3 ] && [ "${AF_CHAIN:-0}" -lt "${AF_MAX_CHAIN:-30}" ]; then
  export AF_CHAIN=$(( ${AF_CHAIN:-0} + 1 ))
  sbatch --dependency=afterany:$SLURM_JOB_ID --export=ALL "$0" "$CONFIG" "$RUN_DIR" "$@"
fi
exit $CODE
