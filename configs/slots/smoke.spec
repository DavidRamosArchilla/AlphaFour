# Smoke test of a packed GPU slot: 3 E1 S-tier runs + the teacher's roles, 16 minutes, signalled once (resume test).
runs/smoke_resnet_s      8 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/smoke_resnet_s model=resnet_s name=smoke_resnet_s run.minutes=16 run.eval_minutes=5 selfplay.threads={threads}
runs/smoke_transformer_s 8 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/smoke_transformer_s model=transformer_s train.weight_decay=0.05 name=smoke_transformer_s run.minutes=16 run.eval_minutes=5 selfplay.threads={threads}
runs/smoke_hybrid_s      8 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/smoke_hybrid_s model=hybrid_s name=smoke_hybrid_s run.minutes=16 run.eval_minutes=5 selfplay.threads={threads}
runs/smoke_teacher       2  python -m alphafour.roles trainer   --config configs/runs/cluster_teacher.yaml --run-dir runs/smoke_teacher --minutes 16
runs/smoke_teacher       8  python -m alphafour.roles evaluator --config configs/runs/cluster_teacher.yaml --run-dir runs/smoke_teacher --poll 120
runs/smoke_teacher       8 python -m alphafour.roles selfplay  --config configs/runs/cluster_teacher.yaml --run-dir runs/smoke_teacher --worker-id slot0 selfplay.threads={threads}
