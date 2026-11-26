#!/bin/bash
# Multi-GPU run on one node: GPU 0 = trainer + evaluator (+ optional self-play), GPUs 1..N-1 =
# self-play workers. Extra nodes can add self-play with selfplay_array.sbatch (same run dir).
# Usage: sbatch --gres=gpu:2 scripts/slurm/roles.sbatch <config.yaml> <run_dir> [key=value ...]
#SBATCH --job-name=af-roles
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
CONFIG=$1; RUN_DIR=$2; shift 2
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh
mkdir -p logs "$RUN_DIR"
NGPU=$(nvidia-smi -L | wc -l)
NSP=$(( NGPU > 1 ? NGPU - 1 : 1 ))
[ "${AF_SELFPLAY_ON_TRAINER_GPU:-1}" = "1" ] && NSP=$(( NSP + (NGPU > 1 ? 1 : 0) ))
THREADS=$(( (${SLURM_CPUS_PER_TASK:-32} - 4) / NSP ))
PIDS=()
CUDA_VISIBLE_DEVICES=0 python -m alphafour.roles trainer --config "$CONFIG" --run-dir "$RUN_DIR" "$@" > "logs/${SLURM_JOB_ID}-trainer.log" 2>&1 &
TRAINER=$!
CUDA_VISIBLE_DEVICES=0 python -m alphafour.roles evaluator --config "$CONFIG" --run-dir "$RUN_DIR" "$@" > "logs/${SLURM_JOB_ID}-evaluator.log" 2>&1 &
PIDS+=($!)
for g in $(seq 1 $(( NGPU - 1 ))); do
  CUDA_VISIBLE_DEVICES=$g python -m alphafour.roles selfplay --config "$CONFIG" --run-dir "$RUN_DIR" --worker-id "${SLURM_JOB_ID}-g$g" selfplay.threads=$THREADS "$@" > "logs/${SLURM_JOB_ID}-selfplay-g$g.log" 2>&1 &
  PIDS+=($!)
done
if [ "${AF_SELFPLAY_ON_TRAINER_GPU:-1}" = "1" ] || [ "$NGPU" -eq 1 ]; then
  CUDA_VISIBLE_DEVICES=0 python -m alphafour.roles selfplay --config "$CONFIG" --run-dir "$RUN_DIR" --worker-id "${SLURM_JOB_ID}-g0" selfplay.threads=$THREADS "$@" > "logs/${SLURM_JOB_ID}-selfplay-g0.log" 2>&1 &
  PIDS+=($!)
fi
forward() { kill -USR1 $TRAINER "${PIDS[@]}" 2>/dev/null; }
trap forward USR1 TERM
wait $TRAINER; CODE=$?
# trainer finished (budget) or was signalled: stop the others
kill -USR1 "${PIDS[@]}" 2>/dev/null; wait
echo "[job $SLURM_JOB_ID] trainer exit $CODE"
if [ "$CODE" -eq 3 ] && [ "${AF_CHAIN:-0}" -lt "${AF_MAX_CHAIN:-30}" ]; then
  export AF_CHAIN=$(( ${AF_CHAIN:-0} + 1 ))
  sbatch --dependency=afterany:$SLURM_JOB_ID --export=ALL "$0" "$CONFIG" "$RUN_DIR" "$@"
fi
exit $CODE
