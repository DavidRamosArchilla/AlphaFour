# Cluster notes

## The cluster we actually got (2026-11-26)
Not the two clusters the runbook assumed: there is **one node** (n001: 4× H200 NVL 141 GB,
2× Xeon 6972P = 192 cores, 750 GB RAM; SLURM partition `gpu`, no walltime limit, FIFO priority),
shared with other groups. Three GPUs were busy, so **everything runs on one H200**. The CPUs are
nearly idle, and we may use many of them.

Consequences:
- The matrix (18 E1 runs × 48 h, 8 E2 runs × 24 h, 2-GPU teacher) does not fit on one GPU.
  The engine saturates at about 1M requests/s per process (8 threads; more threads are slower),
  so one S-tier run cannot fill an H200. Instead, **several runs share the GPU** through CUDA MPS
  (`scripts/slurm/pack.sbatch`, measurements in `bench_h200.md`).
- E1 runs seed 0 only for now (S tier, then M tier). Each tier's three families run
  **concurrently on the same GPU**, so all three see identical conditions. The E3 teacher runs
  alongside throughout. Absolute throughput is therefore lower than with "one GPU per run";
  compare runs **within a phase**, and look at accuracy vs games as well as vs hours.
- E2 runs as one phase with its own baselines (`e2_base_resnet_s`, `e2_base_transformer_s`)
  in the same GPU-sharing conditions, instead of comparing against `e1_resnet_s_s0`.

## Configs
`configs/runs/cluster_rl.yaml` and `cluster_teacher.yaml` were **reconstructed here**. The
originals never reached git: the `.gitignore` line `runs/` also matched `configs/runs/` (now
`/runs/`). The search/training recipe is the code default used locally (600/100 visits,
p_full 0.25, batch 1024, reuse 4). Cluster changes: 2 × 2048 concurrent games, 48 h budget,
evals every 30 min with 64 and 256 visits on all four eval files (pons, random, selfplay,
critical). The aggregate `raw/weak_acc` therefore averages 16 sets (local runs: pons + random
only); per-set values are in `metrics.jsonl`. Teacher: resnet_l, batch 2048, lr 1.5e-3, replay
window up to 8M, 6 days of trainer time.

## Queue (configs/slots/slot0.spec, job chain starting 4584, 2026-11-26 23:28)
| phase | runs | budget | starts |
|---|---|---|---|
| E3 | `e3_teacher_resnet_l` (trainer + evaluator + 1 self-play worker) | 6 days trainer time | now |
| 1 | `e1_{resnet,transformer,hybrid}_s_s0` | 48 h | now |
| 2 | `e1_{resnet,transformer,hybrid}_m_s0` | 48 h | after phase 1 |
| 3 | E2: base/pure/nopcr/zonly/qonly/nodedup/noprefix (resnet_s), base/smolgen/absonly (transformer_s) | 24 h | after phase 2 |
Then (not queued yet): probes `probe_e1_s/m` (need phase 1/2 data), distillation (needs the
teacher), more E1 seeds if GPUs free up.

## Done so far
- Environment: conda env `alphafour` (torch 2.11 + cu128), rustup Rust 1.100; all Rust and
  Python tests pass on the node. Benchmarks: `bench_h200.md`.
- `cpu_book8` (job 4575, 48 cores, 32 min): `data/books/book8.af4b`, 129,498 positions (all
  canonical positions up to 8 plies), 1.1 MB. Empty-board move scores `[-2,-1,0,1,0,-1,-2]` (the
  known exact values). 40 random positions at plies 6–8 agree with a from-scratch solve.
  Shipped as `web/book/book.af4b` (web perfect mode) and embedded in `dist/kaggle_perfect.py`
  (`BOOK_B64`; the file was 1.6 MB without a book, 2.0 MB with it).
- Smoke test (packed slot, MPS, 16 min, signalled halfway): resume works. The ResNet-S run
  reached raw 0.79 / mcts64 0.975 / mcts256 0.985 weak accuracy (runbook expectation ≈0.8 / ≈0.97).

## Unusual things / fixes made here
- `scripts/slurm/env.sh`: always sources conda.sh (batch shells inherit CONDA_EXE but not the
  `conda` function); no `set -u` around `conda activate` (other envs' hooks break); keeps
  `~/.local` site-packages out; resubmitted jobs inherit the partition.
- `scripts/submit_matrix.py`: `gres: null` now drops the default GPU (`cpu_book8` asked for a GPU).
- In one smoke-test process, SIGUSR1 never reached the Python handler: some library had replaced
  it, and the run ignored both the forwarded and a direct signal. run_local/roles now also stop on
  a `STOP` file in the run dir (polled every 5 s), which pack.sbatch writes on the walltime signal.
  The evaluator's sleep (`--poll`, new flag) no longer outlasts SLURM's 15-minute warning.
- At H200 speed one S-tier run writes about 1.2 GB of shards per hour, and /home is a shared,
  95%-full filesystem. pack.sbatch prunes each run to its newest 30M samples every 20 min
  (`scripts/prune_shards.py`). The probe and distillation only read the most recent shards.
- roles-mode eval records now carry `elapsed`/`samples`, so the teacher gets curves vs hours.

## 2026-11-30: slot0 stopped for maintenance (job 4584, 3 d 10 h)
Done: E1 S tier (48 h), probe_e1_s; E1 M tier ran 33.5 h of 48 h. Results and conclusions: `e1.md`.
Problems found and fixed:
- The teacher's trainer died after 5.3 h (2026-11-27 04:49): the shard pruner deleted a file
  between `list_shards()`'s glob and its stat. `list_shards` and the loaders now skip vanished files.
- Its self-play worker then kept generating data with the dead trainer's model for 3 days. When a
  process FAILs, pack.sbatch now stops the other processes of the same run.
- Latent resume bug: the train/generate ratio and the replay window are driven by the cumulative
  sample count (`replay.total`), which was not checkpointed but rebuilt from the shards on disk.
  With pruning, a resumed 48 h run would have stopped training for days. It is now checkpointed
  (old checkpoints: estimated from the samples the trainer has seen).
- Editing a running line of a slot spec now waits for the old process (`touch <run_dir>/STOP`)
  instead of starting a second copy next to it.

## 2026-11-30 → 12-02: slots A (job 4817, 22 h) and B (job 4818, 2 d 8 h)
E5 (plateau branches), probe_e1_m, E2 (12 h), the teacher (60 h trainer time) and distillation
finished. The two RL fine-tunes of the distilled students died at start-up: `train.lr=5e-4` (no
decimal point) is a string to YAML 1.1. parse_overrides now coerces numeric strings. Not rerun:
the distilled students were worse than the RL-trained S models. Results: `phase2.md`.

## 2026-12-03: new shipped model; pure-self-play runs (2 GPUs, slots C and D)
- Shipped `runs/e5_const_resnet_s` v7349 (48 h E1 ResNet-S + 10 h E5 control, 69M games) to
  `web/models/alphafour.onnx` (+ model.json), `dist/kaggle_alphafour.py`, `dist/kaggle_perfect.py`
  (with book8). The exported ONNX reproduces the checkpoint's fixed-visit metrics exactly. Versus the
  old (RTX 4060) model: 99.55 vs 99.03% on critical positions at 100 ms, 98/98 vs 94/98 against the
  solver from all 2-ply openings.
- Slot C (job 5857): E5 control branched into pure self-play for 24 h; pure ResNet-S seed 1 from
  scratch, 48 h. Slot D (job 5858): E1 S tier redone with pure self-play (48 h, three families).

## 2026-12-03 → 12-05: slots C (job 5857) and D (job 5858), pure self-play
E6 (the E5 control branched into 24 h of pure self-play; pure ResNet-S seed 1, 48 h) and E1-pure
(the S tier redone with pure self-play, 48 h) finished. Pure self-play lifts raw core to about 97%
for every family, and the branch gets there within 30 min, but with search no pure model beats the
shipped E5 control (deployment tournament 2026-12-14, `tournament_pure/`, jobs 12249/12250). The
shipped model stays. Results: `phase3.md`.
