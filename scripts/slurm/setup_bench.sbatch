#!/bin/bash
# Build the extension + CLI on a compute node, run the tests and size the runs (GPU evals/s per
# model and batch, engine requests/s per thread count). Assumes the conda env already exists.
#   sbatch scripts/slurm/setup_bench.sbatch
#SBATCH --job-name=af-setup
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/slurm/env.sh
nvidia-smi --query-gpu=name,power.limit,memory.total --format=csv
unset CONDA_PREFIX_1 || true
unset VIRTUAL_ENV; maturin develop -r || exit 1
(cd rust && cargo build --release -p alphafour-cli && cargo test --release -p alphafour-core) || exit 1
python -m pytest -q tests/ || echo "PYTEST FAILED"
python -c "import torch, alphafour; print('torch', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
mkdir -p docs/results/bench_h200
for t in 8 16 32 62; do python -m alphafour.bench engine --threads $t --games 2048 --out docs/results/bench_h200/engine_t$t.json; done
for b in 1024 2048 4096; do
  python -m alphafour.bench gpu --batch $b --models resnet_xs resnet_s transformer_s hybrid_s resnet_m transformer_m hybrid_m resnet_l transformer_l \
    --out docs/results/bench_h200/gpu_b$b.json
done
python -m alphafour.bench cpu --models resnet_xs resnet_s transformer_s hybrid_s --out docs/results/bench_h200/cpu.json
echo "SETUP_BENCH_DONE"
