# Cluster runbook (for the Claude Code agent that runs the jobs)

Goal: run the experiment matrix in `configs/matrix/cluster.yaml` on SLURM, keep runs alive
across walltime limits, and bring **small** results back through git. Read `CLAUDE.md` first.

Clusters available to the user:
- **A**: one node with 4×H200, at most **2 GPUs** for us, walltime > 1 week → long "teacher" run (E3).
- **B**: several nodes with 4×H100, walltime **72 h** → many 1-GPU runs (E1, E2) + CPU jobs.
Both have conda/pip with internet. Jobs are resumable: every script checkpoints on SLURM's
pre-walltime signal and resubmits itself (exit code 3) until the run's `run.minutes` budget is used.

> **Reality check (2026-11-26):** only cluster A exists, and usually only **one** of its GPUs is
> free (node n001, partition `gpu`: always pass `-p gpu`). The experiments therefore run as a
> queue on a packed "GPU slot" instead of one job per run: `AF_MPS=1 sbatch -p gpu --cpus-per-task=96
> --mem=192G --time=4-00:00:00 scripts/slurm/pack.sbatch configs/slots/slot0.spec`. The spec is
> re-read every 30 s: append lines to queue more work (`after=<run_dir>` waits for DONE). The job
> resubmits itself at walltime. See `docs/results/NOTES.md` (what runs and why) and
> `docs/results/bench_h200.md` (why packing + MPS). Pick `--time` so that a job ends before the
> expected start of other users' whole-node jobs (`squeue`, `scontrol show job`); otherwise backfill
> will not start it.

## 0. Clone and inspect
```bash
git clone <repo-url> AlphaFour && cd AlphaFour
cat CLAUDE.md; ls configs/runs configs/matrix
```
Keep large outputs (`runs/`, `logs/`) on a filesystem with enough quota (tens of GB per run for
shards). If `$HOME` is small, symlink `runs` and `logs` to scratch: `ln -s $SCRATCH/af_runs runs`.

## 1. Environment (once per cluster)
```bash
srun --gres=gpu:1 --cpus-per-task=16 --mem=32G --time=01:00:00 --pty bash scripts/setup_cluster_env.sh
```
It creates the conda env `alphafour` (Python 3.11), installs PyTorch (CUDA wheel index in
`AF_TORCH_INDEX`, default cu124 — fine for H100/H200), installs Rust via rustup if missing, builds
the extension (`maturin develop -r`) and the `af` CLI, and runs the tests and `alphafour.bench --quick`.
If the cluster needs modules or another conda location, edit `scripts/slurm/env.sh` (sourced by
all sbatch scripts). Expected: all tests pass; GPU bench prints evals/s per model.

## 2. Size the runs (once per cluster, ~10 min)
```bash
srun --gres=gpu:1 --cpus-per-task=16 --time=00:30:00 --pty bash -c 'source scripts/slurm/env.sh; python -m alphafour.bench'
```
Record the numbers in `docs/results/bench_<cluster>.md`. Rules of thumb:
- the self-play engine needs roughly 1 CPU core per 50–80k network requests/s; the S-tier ResNet on
  an H100 can absorb ~1–2M evals/s, so `--cpus-per-task` (default 16) may be the bottleneck for S
  models — if `[selfplay] ... ev/s` in the logs is far below the GPU bench, raise `--cpus-per-task`
  (and `selfplay.games_per_group`) in the matrix `defaults.sbatch`;
- RAM ≈ 1 GB per 1000 concurrent games + replay (`train.capacity` × 70 B on the GPU).

## 3. Smoke test (30 min wall)
```bash
sbatch --time=00:30:00 scripts/slurm/single_gpu.sbatch configs/runs/cluster_rl.yaml runs/smoke run.minutes=15 run.eval_minutes=5
tail -f logs/af-run-<jobid>.out
```
Expect: `[eval]` lines whose `raw/weak_acc` and `mcts64/weak_acc` increase (≈0.8 / ≈0.97 after
15 min for resnet_s), `ev/s` in the hundreds of thousands, no tracebacks. Then test resumption:
`sbatch --time=00:20:00 scripts/slurm/single_gpu.sbatch configs/runs/cluster_rl.yaml runs/smoke run.minutes=25`
must print `[resume] step ...` and continue. Delete `runs/smoke` afterwards.

## 4. Experiments
All submissions go through the matrix (prints the exact `sbatch` lines; add `--dry-run` first):
```bash
python scripts/submit_matrix.py configs/matrix/cluster.yaml --only '^e1_' --dry-run
python scripts/submit_matrix.py configs/matrix/cluster.yaml --only '^e1_' [--partition P] [--account A]
```
- **E1 (cluster B)** — architecture head-to-head: {resnet, transformer, hybrid} × {S, M} × 3 seeds,
  48 h each, identical search/training settings. 18 GPU jobs.
- **E2 (cluster B)** — ablations at the S tier, 24 h each (`--only '^e2_'`). If E1 shows another
  family is best at S, edit the `grid: {model: [...]}` of the E2 entries first.
- **E3 (cluster A, 2×H200)** — large teacher (`--only '^e3_'`, roles mode: trainer+evaluator+self-play
  on GPU 0, self-play on GPU 1). Choose the family that won E1 (edit `grid.model`: resnet_l,
  transformer_l or hybrid_m). Runs ~6 days.
- **CPU jobs** — `--only '^cpu_'`: opening book (8 plies) for the web "perfect mode" and the Kaggle
  perfect agent. Very CPU-hungry; uses all `--cpus-per-task`.
- **P (after E1)** — `--only '^probe_'`: controlled comparison, every family trained on the same
  frozen E1 self-play data for the same number of steps (needs the `*_s0` runs of E1).
- **D (after E3)** — `--only '^distill_'`: distil the teacher into S/XS students (then §5 fine-tune).

Monitoring: `squeue -u $USER`; `tail logs/<job>.out`; per run `runs/<name>/metrics.jsonl` (JSON lines:
`kind=train` throughput/losses, `kind=eval` solver metrics); TensorBoard in `runs/<name>/tb`.
A run is finished when `runs/<name>/DONE` exists. Jobs resubmit themselves after walltime (check that
a new job id appears in `squeue` with `Dependency`); if a run died with a Python error, fix, then
resubmit the same command — it resumes from `runs/<name>/ckpt/trainer.pt`.

## 5. Distillation (after E3)
Distil the teacher's self-play data into deployable students, then fine-tune them with RL:
```bash
srun --gres=gpu:1 --cpus-per-task=16 --time=12:00:00 bash -c 'source scripts/slurm/env.sh; \
  python -m alphafour.probe --data runs/e3_teacher_resnet_l --models resnet_s transformer_s hybrid_s \
  --steps 60000 --batch 2048 --max-samples 20000000 --out runs/distill_s --save-models'
sbatch scripts/slurm/single_gpu.sbatch configs/runs/cluster_rl.yaml runs/e4_finetune_resnet_s \
  model=resnet_s train.init_from=runs/distill_s/resnet_s.pt train.warmup_steps=0 train.lr=5e-4 run.minutes=1440
```

## 6. Results and deployment candidates
```bash
python scripts/collect_results.py runs/e1_* --out docs/results/e1
python scripts/collect_results.py runs/e2_* runs/e1_resnet_s_s0 --out docs/results/e2
python scripts/collect_results.py runs/e3_* --out docs/results/e3
```
Pick the best model of each candidate run (`runs/<name>/models/model_<v>.pt`, usually the last or
the best `eval` version) and compare them at the deployment budget on CPU (1 thread ONNX Runtime):
```bash
sbatch --cpus-per-task=32 scripts/slurm/cpu.sbatch python -m alphafour.tournament \
  --models runs/A/models/model_X.pt runs/B/models/model_Y.pt --ms 100 500 1000 --positions 1000 \
  --matches --out docs/results/tournament.json
```
Export the chosen model(s):
```bash
python -m alphafour.export runs/A/models/model_X.pt --onnx web/models/alphafour.onnx
python -m alphafour.deploy.build_kaggle az --model runs/A/models/model_X.pt --out dist/kaggle_alphafour.py
```

## 7. What to commit back (and what not)
Commit on a branch `cluster-results` and push:
- `docs/results/**` (markdown, JSON, PNG), `docs/results/bench_<cluster>.md`
- small exported models only: `web/models/*.onnx` (few MB), `dist/*.py`, `data/books/*.af4b` (if < 20 MB)
- a short `docs/results/NOTES.md`: what ran, wall-clock, anything unusual.
Never commit `runs/`, `logs/`, shards, checkpoints or TensorBoard files.

## Troubleshooting
- `maturin` complains about VIRTUAL_ENV and CONDA_PREFIX → `unset CONDA_PREFIX` (venv) or use only conda.
- CUDA OOM at start → lower `selfplay.games_per_group` or `train.capacity`.
- Very low `ev/s` → CPU-bound engine: more `--cpus-per-task`, or larger model tier.
- `torch.compile` errors → `selfplay.infer_compile=false` (≈2× slower inference, still correct).
- NaN losses → keep `train.compile=false` (compiled training gave NaN gradients with torch 2.7).
- Job never resubmits → the cluster may forbid `sbatch` from inside jobs; resubmit manually with the
  same command (the run resumes) or chain with `--dependency=afterany:<jobid>`.
