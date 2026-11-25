# AlphaFour

**EN** · AlphaZero-style Connect 4: a neural network learns the game from scratch by self-play, guided by
Monte-Carlo tree search, and is graded by an exact solver. It compares the AlphaZero ResNet with
Transformer and hybrid networks, and ships a player that runs entirely in the browser (ONNX Runtime
Web + Rust/WebAssembly) and as Kaggle ConnectX agents.
→ **Play**: `web/index.html` (GitHub Pages) · **How it works** (blog): `web/blog/`

**ES** · Conecta 4 al estilo AlphaZero: una red neuronal aprende el juego desde cero jugando contra sí misma,
guiada por búsqueda en árbol de Monte Carlo, y se evalúa con un solver exacto. Compara la ResNet de
AlphaZero con redes Transformer e híbridas, y publica un jugador que funciona por completo en el
navegador (ONNX Runtime Web + Rust/WebAssembly) y como agentes de Kaggle ConnectX.
→ **Jugar**: `web/index.html` (GitHub Pages) · **Cómo funciona** (blog): `web/blog/es.html`

## Quick start
```bash
python -m venv --system-site-packages .venv && source .venv/bin/activate   # needs PyTorch with CUDA
pip install "maturin>=1.9.4,<2" pyyaml tqdm tensorboard onnx onnxruntime pytest
unset CONDA_PREFIX; maturin develop -r                                    # builds the Rust engine
python -m pytest -q tests/ && (cd rust && cargo test --release -p alphafour-core)
python -m alphafour.run_local --config configs/runs/local_resnet_s.yaml   # ~70 min on an RTX 4060
python -m alphafour.play --latest runs/local_resnet_s                     # play in the terminal
```

| What | Where |
|---|---|
| Rust engine: bitboard, MCTS, batched self-play, exact solver | `rust/core` (`cargo test`), CLI `rust/cli` (`af`) |
| Networks (ResNet / Transformer / hybrid), training loop, evaluation | `python/alphafour` |
| Multi-GPU / SLURM runs, experiment matrix | `python/alphafour/roles.py`, `scripts/slurm`, `configs/matrix`, `docs/RUNBOOK_CLUSTER.md` |
| Web game + blog (EN/ES), GitHub Pages workflow | `web/`, `.github/workflows/pages.yml`, `scripts/build_web.sh` |
| Kaggle agents (AlphaZero; perfect solver) | `python -m alphafour.deploy.build_kaggle az|perfect ...` → `dist/` |
| Guide for AI coding agents | `CLAUDE.md` |

## Results
See the blog's results section (`web/blog/results.json`) and `docs/results/`.

## License
MIT. The solver is a clean-room implementation of the algorithms described in Pascal Pons'
tutorial (blog.gamesolver.org); his test positions are downloaded at evaluation time, not redistributed.
