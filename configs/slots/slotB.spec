# GPU slot B (from 2026-11-30; AF_MPS=1, scripts/slurm/pack.sbatch). Format: <run_dir> <threads> [after=...] <command>
# ---- E3 teacher (resnet_l, roles mode), resumed from its checkpoint (5.1 h, v131; the trainer died on
# 2026-11-27 in a race with the shard pruner, now fixed). Budget cut to 60 h of trainer time (E1
# plateaued after ~8 h). To add an LR decay later: edit the trainer line (train.total_steps=...,
# train.decay_frac=...) and `touch runs/e3_teacher_resnet_l/STOP`.
runs/e3_teacher_resnet_l  2 python -m alphafour.roles trainer   --config configs/runs/cluster_teacher.yaml --run-dir runs/e3_teacher_resnet_l model=resnet_l name=e3_teacher_resnet_l run.minutes=3600
runs/e3_teacher_resnet_l  8 python -m alphafour.roles evaluator --config configs/runs/cluster_teacher.yaml --run-dir runs/e3_teacher_resnet_l --poll 900 model=resnet_l name=e3_teacher_resnet_l run.minutes=3600
runs/e3_teacher_resnet_l  8 python -m alphafour.roles selfplay  --config configs/runs/cluster_teacher.yaml --run-dir runs/e3_teacher_resnet_l --worker-id slotB model=resnet_l name=e3_teacher_resnet_l run.minutes=3600 selfplay.threads={threads}

# ---- D: distil the teacher into deployable students, then fine-tune them with RL (runbook §5), 12 h
runs/distill_e3 4 after=runs/e3_teacher_resnet_l bash -c 'python -m alphafour.probe --data runs/e3_teacher_resnet_l --models resnet_s transformer_s hybrid_s resnet_xs --steps 60000 --batch 2048 --max-samples 20000000 --eval-every 10000 --out runs/distill_e3 --save-models && touch runs/distill_e3/DONE'
runs/e4_finetune_resnet_s  8 after=runs/distill_e3 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e4_finetune_resnet_s model=resnet_s train.init_from=runs/distill_e3/resnet_s.pt train.warmup_steps=0 train.lr=5e-4 run.minutes=720 name=e4_finetune_resnet_s selfplay.threads={threads}
runs/e4_finetune_resnet_xs 8 after=runs/distill_e3 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e4_finetune_resnet_xs model=resnet_xs train.init_from=runs/distill_e3/resnet_xs.pt train.warmup_steps=0 train.lr=5e-4 run.minutes=720 name=e4_finetune_resnet_xs selfplay.threads={threads}
