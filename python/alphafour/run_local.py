"""Single-GPU AlphaZero loop: continuous batched self-play (Rust) with training interleaved on
the same CUDA stream, ratio-controlled (`train.reuse` trained samples per generated sample).

  python -m alphafour.run_local --config configs/runs/local_resnet_s.yaml [--run-dir runs/X]
                                [--minutes 70] [key=value overrides]
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch

from . import _engine
from .config import load_config, parse_overrides
from .evaluate import eval_raw, eval_search, load_sets, summarize
from .inference import InferenceRunner, pinned
from .models import build_model, count_flops, count_params, resolve
from .records import as_samples
from .replay import ReplayBuffer
from .rundir import RunDir, ShardWriter, atomic_torch_save
from .train import Trainer


EXIT_RESUBMIT = 3  # stopped by a signal before the budget: resubmit to continue
_STOP = {"flag": False}


def _install_signals():
    def handler(signum, frame):
        _STOP["flag"] = True
        print(f"[signal] {signum}: checkpointing and exiting", flush=True)

    for s in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(s, handler)


def evaluate_model(runner, sets, cfg, threads: int, seed: int = 0) -> dict:
    res = {"raw": eval_raw(runner.evaluate, sets)}
    for v in cfg["eval_visits"]:
        res[f"mcts{v}"] = eval_search(runner.evaluate, sets, v, cfg["eval_search_positions"], threads=threads, seed=seed)
    return res


def flat_eval(res: dict) -> dict:
    out = {}
    for mode, per in res.items():
        out[f"{mode}/weak_acc"] = summarize(per, "weak_acc")
        out[f"{mode}/strict_acc"] = summarize(per, "strict_acc")
        out[f"{mode}/value_acc"] = summarize(per, "value_acc")
        for name, m in per.items():
            out[f"{mode}/{name}/weak_acc"] = m["weak_acc"]
    return out


def run(cfg, run_dir: str, minutes: float | None = None):
    _install_signals()
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda"
    rd = RunDir(run_dir)
    rd.save_config(cfg)
    seed = int(cfg.seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, sp, rc = cfg.train, cfg.selfplay, cfg.run
    model = build_model(cfg.model)
    if tr.get("init_from") and not rd.ckpt_path.exists():
        ck0 = torch.load(tr.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ck0["state_dict"])
        print(f"[init] weights from {tr.init_from}", flush=True)
    n_params, flops = count_params(model), count_flops(model)
    print(f"[init] model {resolve(cfg.model)} params {n_params/1e6:.2f}M flops/eval {flops/1e6:.1f}M", flush=True)
    trainer = Trainer(model, tr, device)
    replay = ReplayBuffer(tr.capacity, device, tr.value_lambda, tr.dedup, tr.dedup_new_weight, dict(tr.window), seed)
    version, elapsed0, games_total = 0, 0.0, 0
    if rd.ckpt_path.exists():
        ck = torch.load(rd.ckpt_path, map_location=device, weights_only=False)
        trainer.load_state_dict(ck["trainer"])
        version, elapsed0, games_total = ck["version"], ck["elapsed"], ck.get("games", 0)
        shards = rd.list_shards()
        for p, *_ in shards:
            try:
                replay.add(as_samples(np.load(p)))
            except FileNotFoundError:  # pruned meanwhile
                pass
        # The trained/generated ratio and the replay window are driven by the cumulative sample count:
        # restore it (old checkpoints: the count that balances the samples the trainer has seen), else a
        # resumed long run whose old shards were pruned would stop training until the count caught up.
        replay.total = max(replay.total, int(ck.get("replay_total", trainer.samples_seen / tr.reuse + tr.min_samples)))
        print(f"[resume] step {trainer.step} version {version} elapsed {elapsed0/60:.1f} min, replay {replay.size} slots from {len(shards)} shards, total {replay.total}", flush=True)
    gpg, G = int(sp.games_per_group), int(sp.n_groups)
    runner = InferenceRunner(trainer.ema, device, max_batch=gpg, bucket=int(sp.infer_bucket), compile=bool(sp.infer_compile))
    threads = int(sp.threads) if int(sp.threads) > 0 else max(1, len(os.sched_getaffinity(0)) - 2)
    engine = _engine.SelfPlayEngine(dict(cfg.search), gpg, G, threads, int(sp.cache_log2), seed + 7919 * version)
    engine.set_model_version(version)
    writer = ShardWriter(rd.worker_dir("local"), int(sp.shard_samples))
    sets = load_sets(rc.eval_sets)
    from torch.utils.tensorboard import SummaryWriter

    tb = SummaryWriter(str(rd.root / "tb"))
    meta = {"model": resolve(cfg.model), "params": n_params, "flops": flops, "name": cfg.name}

    def publish():
        nonlocal version
        runner.load_state_dict(trainer.ema.state_dict())
        version += 1
        engine.set_model_version(version)

    def checkpoint(elapsed):
        writer.flush(version)
        atomic_torch_save({"trainer": trainer.state_dict(), "version": version, "elapsed": elapsed, "games": games_total, "replay_total": replay.total}, rd.ckpt_path)
        rd.publish_model(version, trainer.ema_state(), {**meta, "step": trainer.step, "games": games_total, "elapsed": elapsed})

    def do_eval(elapsed):
        torch.cuda.synchronize()
        publish()
        t = time.time()
        res = evaluate_model(runner, sets, rc, threads=threads, seed=seed)
        flat = flat_eval(res)
        for k, v in flat.items():
            tb.add_scalar(f"eval/{k}", v, trainer.step)
        rec = {"kind": "eval", "version": version, "step": trainer.step, "games": games_total, "elapsed": elapsed, **flat}
        rd.log_metrics(rec)
        (rd.root / "eval" / f"eval_{version:06d}.json").write_text(json.dumps({"rec": rec, "detail": res}, indent=1, default=float))
        brief = " ".join(f"{k}={v:.4f}" for k, v in flat.items() if k.count("/") == 1 and "weak" in k)
        print(f"[eval] v{version} step {trainer.step} games {games_total} {brief} ({time.time() - t:.0f}s)", flush=True)
        return flat

    hin = [pinned((gpg, 2), torch.int64) for _ in range(G)]
    hout = [pinned((gpg, 11), torch.float32) for _ in range(G)]
    hin_np = [h.numpy() for h in hin]
    hout_np = [h.numpy() for h in hout]
    n = [0] * G
    ev = [None] * G
    used = [version] * G
    for g in range(G):
        n[g] = engine.step(g, None, version, hin_np[g])
        ev[g] = runner.launch(hin[g], hout[g], n[g])
    budget = 60.0 * (minutes if minutes is not None else float(rc.minutes))
    t_start = time.time() - elapsed0
    last_log = last_ckpt = last_eval = time.time()
    last_stop_check = 0.0
    it = 0
    acc: dict = {}
    acc_n = 0
    log_t0 = time.time()
    steps0 = trainer.step
    if trainer.step == 0:
        do_eval(0.0)
        last_eval = time.time()
    while True:
        now = time.time()
        elapsed = now - t_start
        if now - last_stop_check >= 5.0:  # a STOP file works even if a library replaced our signal handler
            last_stop_check = now
            if not _STOP["flag"] and rd.stop_requested():
                _STOP["flag"] = True
                print("[signal] STOP file: checkpointing and exiting", flush=True)
        if elapsed >= budget or _STOP["flag"]:
            break
        for g in range(G):
            if ev[g] is not None:
                ev[g].synchronize()
            res = hout_np[g][: n[g]] if n[g] > 0 else None
            n[g] = engine.step(g, res, used[g], hin_np[g])
            ev[g] = runner.launch(hin[g], hout[g], n[g])
            used[g] = version
        it += 1
        if it % int(sp.drain_every) == 0:
            s_raw, g_raw = engine.drain()
            games_total += len(g_raw)
            writer.add(s_raw, g_raw, version)
            if len(s_raw):
                replay.add(as_samples(s_raw))
        target = tr.reuse * max(0, replay.total - tr.min_samples)
        k = 0
        while trainer.samples_seen < target and k < 8:
            parts = trainer.train_step(replay.sample(int(tr.batch_size)))
            k += 1
            for key, v in parts.items():
                acc[key] = acc.get(key, 0.0) + v
            acc_n += 1
            if trainer.step % int(tr.publish_every) == 0:
                publish()
        if now - last_log >= float(rc.log_seconds):
            dt = now - log_t0
            st = engine.stats(True)
            losses = {k: float(v) / max(1, acc_n) for k, v in acc.items()}
            rec = {
                "kind": "train",
                "elapsed": elapsed,
                "version": version,
                "step": trainer.step,
                "games": games_total,
                "games_s": st["games"] / dt,
                "evals_s": st["nn_requests"] / dt,
                "sims_s": st["sims"] / dt,
                "samples_s": st["samples"] / dt,
                "train_steps_s": (trainer.step - steps0) / dt,
                "plies": st["plies"] / max(1, st["games"]),
                "first_win": st["first_wins"] / max(1, st["games"]),
                "draw": st["draws"] / max(1, st["games"]),
                "replay_total": replay.total,
                "replay_size": replay.size,
                "window": replay.window(),
                "lr": trainer.lr_at(trainer.step),
                **{f"loss/{k}": v for k, v in losses.items()},
            }
            rd.log_metrics(rec)
            for k2, v in rec.items():
                if isinstance(v, (int, float)) and k2 not in ("kind",):
                    tb.add_scalar(f"train/{k2}", v, trainer.step)
            print(
                f"[{elapsed/60:5.1f}m] v{version} step {trainer.step} games {games_total} | {rec['games_s']:.0f} g/s "
                f"{rec['evals_s']/1e3:.0f}k ev/s {rec['samples_s']:.0f} smp/s {rec['train_steps_s']:.1f} st/s | plies {rec['plies']:.1f} "
                f"p1win {rec['first_win']:.2f} draw {rec['draw']:.2f} | win {rec['window']} | "
                f"pol {losses.get('policy', 0):.3f} kl {losses.get('policy_kl', 0):.3f} val {losses.get('value', 0):.3f}",
                flush=True,
            )
            acc, acc_n = {}, 0
            log_t0, steps0, last_log = now, trainer.step, now
        if now - last_ckpt >= 60.0 * float(rc.checkpoint_minutes):
            checkpoint(elapsed)
            last_ckpt = now
        if now - last_eval >= 60.0 * float(rc.eval_minutes):
            do_eval(elapsed)
            last_eval = time.time()
    for g in range(G):
        if ev[g] is not None:
            ev[g].synchronize()
    s_raw, g_raw = engine.drain()
    games_total += len(g_raw)
    writer.add(s_raw, g_raw, version)
    elapsed = time.time() - t_start
    if _STOP["flag"] and elapsed < budget:
        checkpoint(elapsed)
        tb.close()
        print(f"[stopped] {elapsed/60:.1f} min, step {trainer.step}: resubmit to continue", flush=True)
        return EXIT_RESUBMIT
    do_eval(elapsed)
    checkpoint(elapsed)
    (rd.root / "DONE").write_text(str(trainer.step))
    tb.close()
    print(f"[done] {elapsed/60:.1f} min, step {trainer.step}, games {games_total}", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--minutes", type=float, default=None)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_intermixed_args()
    cfg = load_config(a.config, parse_overrides(a.overrides))
    run_dir = a.run_dir or f"runs/{cfg.name}"
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    raise SystemExit(run(cfg, run_dir, a.minutes))


if __name__ == "__main__":
    main()
