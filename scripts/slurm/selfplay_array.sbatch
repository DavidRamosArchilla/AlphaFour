#!/bin/bash
# Extra self-play workers (one per GPU) for a run whose trainer runs elsewhere (roles.sbatch).
# Usage: sbatch --array=0-3 --gres=gpu:4 scripts/slurm/selfplay_array.sbatch <config.yaml> <run_dir> [key=value ...]
# Workers stop by themselves when <run_dir>/DONE appears; resubmit if the walltime ends first.
#SBATCH --job-name=af-selfplay
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=72:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/%x-%A_%a.out
set -uo pipefail
CONFIG=$1; RUN_DIR=$2; shift 2
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh
NGPU=$(nvidia-smi -L | wc -l)
THREADS=$(( (${SLURM_CPUS_PER_TASK:-64} - 2) / NGPU ))
PIDS=()
for g in $(seq 0 $(( NGPU - 1 ))); do
  CUDA_VISIBLE_DEVICES=$g python -m alphafour.roles selfplay --config "$CONFIG" --run-dir "$RUN_DIR" --worker-id "${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID:-0}-g$g" selfplay.threads=$THREADS "$@" &
  PIDS+=($!)
done
trap 'kill -USR1 "${PIDS[@]}" 2>/dev/null' USR1 TERM
wait
if [ ! -f "$RUN_DIR/DONE" ] && [ "${AF_CHAIN:-0}" -lt "${AF_MAX_CHAIN:-30}" ]; then
  export AF_CHAIN=$(( ${AF_CHAIN:-0} + 1 ))
  sbatch --dependency=afterany:$SLURM_JOB_ID --export=ALL "$0" "$CONFIG" "$RUN_DIR" "$@"
fi
