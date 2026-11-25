#!/bin/bash
# One-time environment setup on a cluster with conda + internet. Run on a COMPUTE node with a GPU
# (e.g. `srun --gres=gpu:1 --cpus-per-task=16 --pty bash scripts/setup_cluster_env.sh`).
#   AF_CONDA_ENV   env name (default alphafour)
#   AF_TORCH_INDEX PyTorch wheel index (default cu124; H100/H200 work with cu121+)
set -euo pipefail
ENV=${AF_CONDA_ENV:-alphafour}
INDEX=${AF_TORCH_INDEX:-https://download.pytorch.org/whl/cu124}
cd "$(dirname "$0")/.."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | grep -q "^$ENV " || conda create -y -n "$ENV" python=3.11
conda activate "$ENV"
python -m pip install --upgrade pip
python -m pip install torch --index-url "$INDEX"
python -m pip install "numpy>=1.26" pyyaml tqdm tensorboard "maturin>=1.9.4,<2" onnx onnxruntime pytest
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  source "$HOME/.cargo/env"
fi
cargo --version
unset CONDA_PREFIX_1 || true
VIRTUAL_ENV= maturin develop -r
(cd rust && cargo build --release -p alphafour-cli && cargo test --release -p alphafour-core)
python -m pytest -q tests/test_python.py
python -c "import torch, alphafour; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
python -m alphafour.bench --quick || true
echo "environment '$ENV' ready"
