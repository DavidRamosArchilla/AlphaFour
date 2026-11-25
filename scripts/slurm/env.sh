# Sourced by every sbatch script. Edit for your cluster (modules, conda env name, scratch paths).
# The cluster agent should adapt this file once (see docs/RUNBOOK_CLUSTER.md, step 1).
if [ -n "${AF_ENV_HOOK:-}" ]; then source "$AF_ENV_HOOK"; fi
if command -v module >/dev/null 2>&1; then
  : # module load cuda/12.4   # only if your PyTorch wheel needs a system CUDA (usually not)
fi
if [ -z "${CONDA_EXE:-}" ] && [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then source "$HOME/miniconda3/etc/profile.d/conda.sh"; fi
conda activate "${AF_CONDA_ENV:-alphafour}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1          # numpy/torch CPU threads; the Rust engine has its own pool
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor}"
