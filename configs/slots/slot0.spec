# GPU slot 0 (one H200, AF_MPS=1): queue of the cluster experiments, run by scripts/slurm/pack.sbatch.
# Format: <run_dir> <threads> [after=<dir>,...] <command>   ({threads} = engine threads; 8 is the
# engine's sweet spot on this node, docs/results/bench_h200.md).
# Only one GPU is free, so experiments are packed: every phase runs its runs concurrently under
# identical conditions, next to the E3 teacher, which runs throughout (6 days of trainer time).

# ---- E3 teacher: resnet_l, roles mode (trainer + evaluator + self-play worker), runs throughout
runs/e3_teacher_resnet_l  2 python -m alphafour.roles trainer   --config configs/runs/cluster_teacher.yaml --run-dir runs/e3_teacher_resnet_l model=resnet_l name=e3_teacher_resnet_l
runs/e3_teacher_resnet_l  8 python -m alphafour.roles evaluator --config configs/runs/cluster_teacher.yaml --run-dir runs/e3_teacher_resnet_l --poll 900 model=resnet_l name=e3_teacher_resnet_l
runs/e3_teacher_resnet_l  8 python -m alphafour.roles selfplay  --config configs/runs/cluster_teacher.yaml --run-dir runs/e3_teacher_resnet_l --worker-id slot0 model=resnet_l name=e3_teacher_resnet_l selfplay.threads={threads}

# ---- phase 1: E1 S tier, seed 0, 48 h
runs/e1_resnet_s_s0       8 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e1_resnet_s_s0 model=resnet_s seed=0 name=e1_resnet_s_s0 selfplay.threads={threads}
runs/e1_transformer_s_s0  8 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e1_transformer_s_s0 model=transformer_s seed=0 train.weight_decay=0.05 name=e1_transformer_s_s0 selfplay.threads={threads}
runs/e1_hybrid_s_s0       8 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e1_hybrid_s_s0 model=hybrid_s seed=0 name=e1_hybrid_s_s0 selfplay.threads={threads}

# ---- phase 2: E1 M tier, seed 0, 48 h (after phase 1)
runs/e1_resnet_m_s0       8 after=runs/e1_resnet_s_s0,runs/e1_transformer_s_s0,runs/e1_hybrid_s_s0 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e1_resnet_m_s0 model=resnet_m seed=0 train.lr=1.5e-3 name=e1_resnet_m_s0 selfplay.threads={threads}
runs/e1_transformer_m_s0  8 after=runs/e1_resnet_s_s0,runs/e1_transformer_s_s0,runs/e1_hybrid_s_s0 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e1_transformer_m_s0 model=transformer_m seed=0 train.weight_decay=0.05 train.lr=1.0e-3 name=e1_transformer_m_s0 selfplay.threads={threads}
runs/e1_hybrid_m_s0       8 after=runs/e1_resnet_s_s0,runs/e1_transformer_s_s0,runs/e1_hybrid_s_s0 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e1_hybrid_m_s0 model=hybrid_m seed=0 train.lr=1.5e-3 name=e1_hybrid_m_s0 selfplay.threads={threads}

# ---- phase 3: E2 ablations at the S tier, seed 0, 24 h (after phase 2). The baselines run in the
# same phase (same GPU sharing) instead of comparing against e1_resnet_s_s0 from phase 1.
runs/e2_base_resnet_s        8 after=runs/e1_resnet_m_s0,runs/e1_transformer_m_s0,runs/e1_hybrid_m_s0 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e2_base_resnet_s model=resnet_s run.minutes=1440 name=e2_base_resnet_s selfplay.threads={threads}
runs/e2_pure_resnet_s        8 after=runs/e1_resnet_m_s0,runs/e1_transformer_m_s0,runs/e1_hybrid_m_s0 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e2_pure_resnet_s model=resnet_s search.tactics=false search.solver_bounds=false search.adjudicate=false run.minutes=1440 name=e2_pure_resnet_s selfplay.threads={threads}
runs/e2_nopcr_resnet_s       8 after=runs/e1_resnet_m_s0,runs/e1_transformer_m_s0,runs/e1_hybrid_m_s0 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e2_nopcr_resnet_s model=resnet_s search.p_full=1.0 search.full_visits=225 search.fast_visits=225 run.minutes=1440 name=e2_nopcr_resnet_s selfplay.threads={threads}
runs/e2_zonly_resnet_s       8 after=runs/e1_resnet_m_s0,runs/e1_transformer_m_s0,runs/e1_hybrid_m_s0 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e2_zonly_resnet_s model=resnet_s train.value_lambda=0.0 run.minutes=1440 name=e2_zonly_resnet_s selfplay.threads={threads}
runs/e2_qonly_resnet_s       8 after=runs/e1_resnet_m_s0,runs/e1_transformer_m_s0,runs/e1_hybrid_m_s0 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e2_qonly_resnet_s model=resnet_s train.value_lambda=1.0 run.minutes=1440 name=e2_qonly_resnet_s selfplay.threads={threads}
runs/e2_nodedup_resnet_s     8 after=runs/e1_resnet_m_s0,runs/e1_transformer_m_s0,runs/e1_hybrid_m_s0 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e2_nodedup_resnet_s model=resnet_s train.dedup=false run.minutes=1440 name=e2_nodedup_resnet_s selfplay.threads={threads}
runs/e2_noprefix_resnet_s    8 after=runs/e1_resnet_m_s0,runs/e1_transformer_m_s0,runs/e1_hybrid_m_s0 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e2_noprefix_resnet_s model=resnet_s search.prefix_prob=0.0 run.minutes=1440 name=e2_noprefix_resnet_s selfplay.threads={threads}
runs/e2_base_transformer_s   8 after=runs/e1_resnet_m_s0,runs/e1_transformer_m_s0,runs/e1_hybrid_m_s0 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e2_base_transformer_s model=transformer_s train.weight_decay=0.05 run.minutes=1440 name=e2_base_transformer_s selfplay.threads={threads}
runs/e2_smolgen_transformer_s 8 after=runs/e1_resnet_m_s0,runs/e1_transformer_m_s0,runs/e1_hybrid_m_s0 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e2_smolgen_transformer_s 'model={preset: transformer_s, smolgen: 64}' train.weight_decay=0.05 run.minutes=1440 name=e2_smolgen_transformer_s selfplay.threads={threads}
runs/e2_absonly_transformer_s 8 after=runs/e1_resnet_m_s0,runs/e1_transformer_m_s0,runs/e1_hybrid_m_s0 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e2_absonly_transformer_s 'model={preset: transformer_s, rel_bias: false}' train.weight_decay=0.05 run.minutes=1440 name=e2_absonly_transformer_s selfplay.threads={threads}

# ---- P: controlled probes, every family trained on the same frozen E1 data (after each tier)
runs/probe_e1_s 4 after=runs/e1_resnet_s_s0,runs/e1_transformer_s_s0,runs/e1_hybrid_s_s0 bash -c 'python -m alphafour.probe --data runs/e1_resnet_s_s0 runs/e1_transformer_s_s0 runs/e1_hybrid_s_s0 --models resnet_s transformer_s hybrid_s --steps 40000 --batch 2048 --max-samples 12000000 --eval-every 5000 --out runs/probe_e1_s && touch runs/probe_e1_s/DONE'
runs/probe_e1_m 4 after=runs/e1_resnet_m_s0,runs/e1_transformer_m_s0,runs/e1_hybrid_m_s0 bash -c 'python -m alphafour.probe --data runs/e1_resnet_m_s0 runs/e1_transformer_m_s0 runs/e1_hybrid_m_s0 --models resnet_m transformer_m hybrid_m --steps 40000 --batch 2048 --max-samples 12000000 --eval-every 5000 --out runs/probe_e1_m && touch runs/probe_e1_m/DONE'

# ---- D: distil the teacher into deployable students, then fine-tune them with RL (runbook §5)
runs/distill_e3 4 after=runs/e3_teacher_resnet_l bash -c 'python -m alphafour.probe --data runs/e3_teacher_resnet_l --models resnet_s transformer_s hybrid_s resnet_xs --steps 60000 --batch 2048 --max-samples 20000000 --eval-every 10000 --out runs/distill_e3 --save-models && touch runs/distill_e3/DONE'
runs/e4_finetune_resnet_s  8 after=runs/distill_e3 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e4_finetune_resnet_s model=resnet_s train.init_from=runs/distill_e3/resnet_s.pt train.warmup_steps=0 train.lr=5e-4 run.minutes=1440 name=e4_finetune_resnet_s selfplay.threads={threads}
runs/e4_finetune_resnet_xs 8 after=runs/distill_e3 python -m alphafour.run_local --config configs/runs/cluster_rl.yaml --run-dir runs/e4_finetune_resnet_xs model=resnet_xs train.init_from=runs/distill_e3/resnet_xs.pt train.warmup_steps=0 train.lr=5e-4 run.minutes=1440 name=e4_finetune_resnet_xs selfplay.threads={threads}
