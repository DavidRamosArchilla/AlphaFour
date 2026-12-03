# GPU slot D (from 2026-12-03; AF_MPS=1, scripts/slurm/pack.sbatch). Format: <run_dir> <threads> [after=...] <command>
# ---- E1-pure: the S-tier architecture head-to-head redone with pure self-play (no tactics, solver
# bounds or adjudication in self-play), 48 h, seed 0, the three families packed on one GPU.
runs/e1p_resnet_s_s0      8 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e1p_resnet_s_s0 model=resnet_s seed=0 search.tactics=false search.solver_bounds=false search.adjudicate=false name=e1p_resnet_s_s0 selfplay.threads={threads}
runs/e1p_transformer_s_s0 8 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e1p_transformer_s_s0 model=transformer_s seed=0 train.weight_decay=0.05 search.tactics=false search.solver_bounds=false search.adjudicate=false name=e1p_transformer_s_s0 selfplay.threads={threads}
runs/e1p_hybrid_s_s0      8 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e1p_hybrid_s_s0 model=hybrid_s seed=0 search.tactics=false search.solver_bounds=false search.adjudicate=false name=e1p_hybrid_s_s0 selfplay.threads={threads}
