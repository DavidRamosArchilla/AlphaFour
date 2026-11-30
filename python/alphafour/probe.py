"""Controlled architecture comparison (supervised "probe") and distillation.

Train several architectures on the SAME frozen self-play data (shards from one or more runs),
for the same number of steps, and compare held-out losses and solver-measured accuracy.

  python -m alphafour.probe --data runs/local_resnet_s runs/local_transformer_s \
      --models resnet_s transformer_s hybrid_s --steps 6000 --out runs/probe_local

Distillation (teacher run → student weights usable as train.init_from):
  python -m alphafour.probe --data runs/e3_teacher_resnet_l --models resnet_s --steps 60000 \
      --out runs/distill_resnet_s --save-models
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .config import load_config
from .evaluate import eval_raw, load_sets, summarize
from .inference import InferenceRunner
from .models import build_model, count_flops, count_params, resolve
from .records import as_samples
from .replay import ReplayBuffer
from .rundir import RunDir, atomic_torch_save
from .train import Trainer, soft_ce

FAMILY_HP = {"resnet": {"lr": 1e-3, "weight_decay": 0.01}, "transformer": {"lr": 1e-3, "weight_decay": 0.05}, "hybrid": {"lr": 1e-3, "weight_decay": 0.03}}


def load_data(dirs, max_samples: int, val_frac: float = 0.05, seed: int = 0):
    """Most recent shards of each run (equal share), split train/val by game."""
    per_run = max_samples // max(1, len(dirs))
    train, val = [], []
    for ri, d in enumerate(dirs):
        shards = RunDir(d).list_shards()[::-1]
        got = 0
        parts = []
        for p, *_ in shards:
            try:
                s = as_samples(np.load(p))
            except FileNotFoundError:  # pruned meanwhile
                continue
            parts.append(s)
            got += len(s)
            if got >= per_run:
                break
        s = np.concatenate(parts) if parts else np.zeros(0, dtype=as_samples(np.zeros((0, 64), np.uint8)).dtype)
        h = (s["game_seq"].astype(np.uint64) * np.uint64(2654435761) + np.uint64(ri * 97 + seed)) % np.uint64(1000)
        is_val = h < np.uint64(int(val_frac * 1000))
        train.append(s[~is_val])
        val.append(s[is_val])
        print(f"[data] {d}: {len(s)} samples ({is_val.sum()} val)", flush=True)
    return np.concatenate(train), np.concatenate(val)


@torch.no_grad()
def val_losses(trainer: Trainer, vbuf: ReplayBuffer, batches: int = 20, bs: int = 2048) -> dict:
    model = trainer.ema
    g = torch.Generator(device=vbuf.device)
    g.manual_seed(1234)
    tot = {"policy": 0.0, "value": 0.0}
    from .encoding import encode

    for _ in range(batches):
        idx = torch.randint(0, vbuf.size, (bs,), device=vbuf.device, generator=g)
        planes = encode(vbuf.boards[idx])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(planes)
        tot["policy"] += float(soft_ce(out["policy"], vbuf.pi[idx].float()).mean())
        tot["value"] += float(soft_ce(out["wdl"], vbuf.vt[idx].float()).mean())
    return {k: v / batches for k, v in tot.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--models", nargs="+", default=["resnet_s", "transformer_s", "hybrid_s"])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--max-samples", type=int, default=4_000_000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-sets", nargs="*", default=["data/eval/pons.npz", "data/eval/random.npz", "data/eval/selfplay.npz", "data/eval/critical.npz"])
    ap.add_argument("--out", default="runs/probe")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-models", action="store_true")
    ap.add_argument("--value-lambda", type=float, default=0.5)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr_s, va_s = load_data(a.data, a.max_samples, seed=a.seed)
    window = {"c": 1e12, "alpha": 0.75, "beta": 0.4, "max": 10**12}
    tbuf = ReplayBuffer(len(tr_s) + 1, "cuda", a.value_lambda, dedup=False, window=window, seed=a.seed)
    tbuf.add(tr_s)
    vbuf = ReplayBuffer(len(va_s) + 1, "cuda", a.value_lambda, dedup=False, window=window, seed=a.seed + 1)
    vbuf.add(va_s)
    sets = load_sets(a.eval_sets)
    print(f"[data] train {tbuf.size} val {vbuf.size}; eval sets {[s.name for s in sets]}", flush=True)
    results = []
    for name in a.models:
        torch.manual_seed(a.seed)
        arch = resolve(name)
        fam = arch["arch"]
        cfg = load_config(None, {"train": {**FAMILY_HP[fam], "warmup_steps": 500, "total_steps": a.steps, "decay_frac": 0.3, "compile": False}})
        model = build_model(arch)
        tr = Trainer(model, cfg.train, "cuda")
        t0 = time.time()
        curve = []
        for step in range(1, a.steps + 1):
            tr.train_step(tbuf.sample(a.batch))
            if step % a.eval_every == 0 or step == a.steps:
                vl = val_losses(tr, vbuf)
                runner = InferenceRunner(tr.ema, "cuda", max_batch=1024, bucket=1024, use_graphs=False)
                raw = eval_raw(runner.evaluate, sets)
                rec = {"step": step, "time": time.time() - t0, **{f"val_{k}": v for k, v in vl.items()}, "raw_weak_acc": summarize(raw, "weak_acc"), "raw_value_acc": summarize(raw, "value_acc"), "per_set": {k: v["weak_acc"] for k, v in raw.items()}}
                curve.append(rec)
                print(f"[{name}] step {step} val_pol {vl['policy']:.4f} val_val {vl['value']:.4f} raw_weak {rec['raw_weak_acc']:.4f} raw_value {rec['raw_value_acc']:.4f} ({rec['time']:.0f}s)", flush=True)
        res = {"model": name, "arch": arch, "params": count_params(model), "mflops": count_flops(model) / 1e6, "final": curve[-1], "curve": curve}
        results.append(res)
        if a.save_models:
            atomic_torch_save({"version": 0, "state_dict": tr.ema_state(), "meta": {"model": arch, "probe": str(out)}}, out / f"{name}.pt")
        (out / "results.json").write_text(json.dumps(results, indent=1, default=float))
    lines = ["| model | params | MFLOPs | val policy CE | val value CE | raw weak acc | raw value acc |", "|---|---|---|---|---|---|---|"]
    for r in results:
        f = r["final"]
        lines.append(f"| {r['model']} | {r['params']/1e6:.2f}M | {r['mflops']:.0f} | {f['val_policy']:.4f} | {f['val_value']:.4f} | {f['raw_weak_acc']:.4f} | {f['raw_value_acc']:.4f} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
