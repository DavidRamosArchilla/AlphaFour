# GPU slot C (from 2026-12-03; AF_MPS=1, scripts/slurm/pack.sbatch). Format: <run_dir> <threads> [after=...] <command>
# "pure" self-play = no tactics, MCTS-solver bounds or adjudication while generating data (E2: +13 pp raw
# policy); evaluation and deployment still search with them.
# ---- E6: the 58 h E5 control branched into pure self-play for 24 h (opening experience + pure tactics)
runs/e6_purebranch_resnet_s 8 bash -c 'python scripts/fork_run.py runs/e5_const_resnet_s runs/e6_purebranch_resnet_s && exec python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e6_purebranch_resnet_s model=resnet_s seed=0 search.tactics=false search.solver_bounds=false search.adjudicate=false run.minutes=4920 name=e6_purebranch_resnet_s selfplay.threads={threads}'
# ---- E6: second seed of pure ResNet-S from scratch, 48 h (replicates E1-pure's ResNet, slot D)
runs/e6_pure_resnet_s_s1 8 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e6_pure_resnet_s_s1 model=resnet_s seed=1 search.tactics=false search.solver_bounds=false search.adjudicate=false name=e6_pure_resnet_s_s1 selfplay.threads={threads}
