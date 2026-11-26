#!/bin/bash
# Run an arbitrary command on one GPU (probe, distillation, evaluation). Usage:
#   sbatch scripts/slurm/gpu_cmd.sbatch python -m alphafour.probe --data runs/e1_resnet_s_s0 ... --out runs/probe_e1
#SBATCH --job-name=af-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh
echo "[job $SLURM_JOB_ID] $(hostname): $*"
srun "$@"
