# AlphaFour — guide for Claude Code agents

AlphaZero-style Connect 4 (6×7): self-play reinforcement learning with a Rust engine (bitboard,
MCTS, batched self-play, exact solver) and PyTorch networks (ResNet vs transformer vs hybrid).
The shipped agent must be fast: it runs in a static web page (ONNX Runtime Web) and as a Kaggle
ConnectX agent (pure Python + numpy, 2 s/move). The exact solver is used **only for evaluation**
of the AlphaZero agent (plus a separate "perfect" Kaggle agent and an optional web mode).

If you are the agent that runs jobs on a SLURM cluster, follow `docs/RUNBOOK_CLUSTER.md`.

## Layout
- `rust/core` — engine library (no Python): `board.rs` (bitboard), `mcts/` (PUCT, W/D/L stats,
  MCTS-Solver bounds, tactics, tree reuse), `batch/` (SelfPlayEngine, AnalysisEngine, Searcher),
  `solver/` (negamax solver, transposition table, opening book), `records.rs` (64-byte records).
- `rust/py` — PyO3 bindings → `alphafour._engine`. `rust/wasm` — wasm-bindgen bindings for `web/`.
  `rust/cli` — `af` tool (perft, solve, pons test sets, book generation, engine bench).
- `python/alphafour` — `models/` (resnet, transformer, hybrid, shared heads, PRESETS), `encoding.py`
  (GPU planes), `inference.py` (CUDA graphs), `replay.py` (GPU replay + dedup), `train.py`
  (Trainer), `run_local.py` (single-GPU loop), `roles.py` (multi-GPU trainer/selfplay/evaluator),
  `evaluate.py` (solver-based metrics), `probe.py` (supervised arch comparison / distillation),
  `export.py` (ONNX + numpy), `bench.py`, `play.py`, `deploy/` (numpy net, Kaggle builders).
- `configs/` — YAML run configs (`base:` inheritance) and `matrix/cluster.yaml` (experiment matrix).
- `scripts/` — eval-set builder, SLURM scripts, matrix submitter, results collector, web build.
- `data/eval/*.npz` — solver-labelled evaluation sets (committed, small). `runs/` is never committed.
- `web/` — static site (GitHub Pages): game + blog (EN/ES). `dist/` — built Kaggle agents.

## Build & test
```bash
# local (venv reusing the system torch): source .venv/bin/activate
unset CONDA_PREFIX            # maturin refuses when both VIRTUAL_ENV and CONDA_PREFIX are set
maturin develop -r            # builds rust/py into the active env (always release mode)
(cd rust && cargo test --release -p alphafour-core && cargo build --release -p alphafour-cli)
python -m pytest -q tests/
python -m alphafour.bench --quick
# web engine (needs: rustup target add wasm32-unknown-unknown; cargo install wasm-bindgen-cli --version 0.2.100)
scripts/build_web.sh
```
Rust 1.86 is the oldest tested toolchain (`rust-version = 1.85`). `.cargo/config.toml` pins
`target-cpu=x86-64-v3`; never use `native` (cluster nodes differ).

## Invariants (read before touching the engine or training code)
- **Perspective**: a tree node's `w/d/bound` are from the view of the player who moved INTO the node;
  network W/D/L is from the side to move at the evaluated position (`Tree::backup` flips). Sample
  `outcome` and `search_wdl` are from the sample's side to move.
- **Canonical orientation**: positions sent to the network are canonical under left-right mirror
  (`min(key, mirror(key))`); policies are flipped back for mirrored requests. The replay buffer
  stores canonical positions; training applies random mirroring.
- **Network row format** (`NN_OUT = 11`): 7 policy logits (illegal columns ≈ -1e4), W/D/L
  probabilities, plies-to-end. Input planes `[B, 5, 6, 7]`, row 0 = bottom: mine, theirs,
  playable cells, side-to-move-is-first (constant), ones. Rust `Board::encode_planes`, Python
  `encoding.encode`, the Kaggle template and the web worker must stay identical (tests check it).
- **Records** (`records.rs` ↔ `records.py`): 64-byte `Sample` / `GameRecord`; bump `RECORD_VERSION`
  and update both sides if you change them (`tests/test_python.py::test_record_layout`).
- Pons solver code is AGPL: the solver here is a clean-room implementation — do not paste his code.

## Conventions
- Configs: `python -m alphafour.run_local --config configs/runs/X.yaml key.sub=value ...` (overrides are
  YAML-parsed). Run directories: `runs/<name>/{config.yaml,selfplay/,models/,ckpt/,eval/,tb/,metrics.jsonl}`.
- All shared-filesystem writes are atomic (`rundir.py`: tmp + fsync + rename). Readers only look at
  final names (`s_*.npy`, `model_*.pt`, `LATEST`).
- Exit code 3 from `run_local`/`roles` = interrupted by a signal before the time budget → resubmit
  (the sbatch scripts do this automatically, up to `AF_MAX_CHAIN`).
- Commit results only as small text/JSON/PNG files and small exported models; never shards/checkpoints.
- Docs for humans are bilingual (EN/ES) and blog-style (`web/blog/`); operational docs are English.
