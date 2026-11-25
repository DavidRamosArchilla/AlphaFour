#!/bin/bash
# Generic CPU job (solver labelling, opening books). Usage:
#   sbatch --cpus-per-task=64 scripts/slurm/cpu.sbatch rust/target/release/af book --depth 8 --out data/books/book8.af4b
#SBATCH --job-name=af-cpu
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh
export RAYON_NUM_THREADS=${SLURM_CPUS_PER_TASK:-64}
echo "[job $SLURM_JOB_ID] $(hostname): $*"
srun "$@"
