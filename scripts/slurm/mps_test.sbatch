#!/bin/bash
# Does CUDA MPS raise the aggregate throughput of several processes sharing one GPU?
# Concurrent inference benches with a synchronised measurement window, time-sliced vs MPS.
#   sbatch scripts/slurm/mps_test.sbatch
#SBATCH --job-name=af-mps
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh
B=scripts/gpu_share_bench.py
group() {  # $1 = label, rest = models
  local label=$1; shift
  local t0=$(( $(date +%s) + 150 ))
  echo "== $label: $*"
  for m in "$@"; do python "$B" "$m" 1024 $t0 15 & done; wait
}
for m in resnet_s transformer_s hybrid_s resnet_m resnet_l; do group "solo" $m; done
group "time-sliced" resnet_s transformer_s hybrid_s
group "time-sliced" resnet_s resnet_s resnet_s resnet_l
group "time-sliced" resnet_m transformer_m hybrid_m resnet_l
export CUDA_MPS_PIPE_DIRECTORY=/tmp/af-mps-$SLURM_JOB_ID/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/af-mps-$SLURM_JOB_ID/log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d && echo "MPS started"
group "MPS" resnet_s transformer_s hybrid_s
group "MPS" resnet_s resnet_s resnet_s resnet_l
group "MPS" resnet_m transformer_m hybrid_m resnet_l
echo quit | nvidia-cuda-mps-control
echo MPS_TEST_DONE
