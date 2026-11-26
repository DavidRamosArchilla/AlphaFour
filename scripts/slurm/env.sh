# Sourced by every sbatch script. Edit for your cluster (modules, conda env name, scratch paths).
# The cluster agent should adapt this file once (see docs/RUNBOOK_CLUSTER.md, step 1).
if [ -n "${AF_ENV_HOOK:-}" ]; then source "$AF_ENV_HOOK"; fi
if command -v module >/dev/null 2>&1; then
  : # module load cuda/12.4   # only if your PyTorch wheel needs a system CUDA (usually not)
fi
# The `conda` shell function is not inherited by batch shells even when CONDA_EXE is: always
# source conda.sh (from CONDA_EXE's install, else the usual home locations).
if [ "$(type -t conda)" != "function" ]; then
  for _p in "${CONDA_EXE:+$(dirname "$(dirname "$CONDA_EXE")")}" "$HOME/miniconda" "$HOME/miniconda3" "$HOME/miniforge3"; do
    if [ -n "$_p" ] && [ -f "$_p/etc/profile.d/conda.sh" ]; then source "$_p/etc/profile.d/conda.sh"; break; fi
  done
fi
# activate/deactivate hooks of other envs often reference unset variables: no `set -u` here
case $- in *u*) _af_nounset=1; set +u ;; *) _af_nounset=0 ;; esac
conda activate "${AF_CONDA_ENV:-alphafour}"
if [ "$_af_nounset" = 1 ]; then set -u; fi
if [ -f "$HOME/.cargo/env" ]; then source "$HOME/.cargo/env"; fi
export PYTHONNOUSERSITE=1         # keep ~/.local site-packages out of the env
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1          # numpy/torch CPU threads; the Rust engine has its own pool
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor}"
# jobs resubmitted from inside a job go to the same partition (clusters without a default partition)
if [ -n "${SLURM_JOB_PARTITION:-}" ]; then export SBATCH_PARTITION="${SBATCH_PARTITION:-$SLURM_JOB_PARTITION}"; fi
