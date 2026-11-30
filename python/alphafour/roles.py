"""Multi-process / multi-GPU / multi-node training: independent roles sharing one run directory
on a shared filesystem (no RPC). Every role is resumable and exits cleanly on SIGUSR1/SIGTERM
(SLURM sends these before the walltime) with exit code 3 = "please resubmit me".

  python -m alphafour.roles trainer   --config C --run-dir R [--minutes M]
  python -m alphafour.roles selfplay  --config C --run-dir R [--worker-id ID] [--minutes M]
  python -m alphafour.roles evaluator --config C --run-dir R [--every 1] [--poll 60]

The trainer publishes models/model_<v>.pt + models/LATEST; self-play workers hot-reload them and
write sample shards to selfplay/<worker>/; the trainer ingests new shards and keeps the ratio
trained/generated ≈ train.reuse (it waits for data, self-play never waits for the trainer).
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
from .evaluate import load_sets
from .inference import InferenceRunner, pinned
from .models import build_model, count_flops, count_params, resolve
from .records import as_samples
from .replay import ReplayBuffer
from .rundir import RunDir, ShardWriter, atomic_torch_save
from .train import Trainer

EXIT_RESUBMIT = 3
_STOP = {"flag": False}


def _install_signals():
    def handler(signum, frame):
        _STOP["flag"] = True
        print(f"[signal] {signum}: finishing and checkpointing", flush=True)

    for s in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(s, handler)


_LAST_STOP_CHECK = {"t": 0.0}


def _stop(rd: RunDir) -> bool:
    """True once a signal arrived or the run dir holds a STOP file (checked at most every 5 s)."""
    now = time.time()
    if not _STOP["flag"] and now - _LAST_STOP_CHECK["t"] >= 5.0:
        _LAST_STOP_CHECK["t"] = now
        if rd.stop_requested():
            _STOP["flag"] = True
            print("[signal] STOP file: finishing and checkpointing", flush=True)
    return _STOP["flag"]


def _sleep(rd: RunDir, seconds: float):
    """time.sleep that returns early on a stop request (a signal alone does not cut a sleep short)."""
    end = time.time() + seconds
    while not _stop(rd) and time.time() < end:
        time.sleep(min(5.0, max(0.0, end - time.time())))


def available_threads() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover
        return os.cpu_count() or 4


def _setup_torch():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


# ------------------------------------------------------------------------------------ trainer
def trainer_role(cfg, run_dir: str, minutes: float | None = None) -> int:
    _setup_torch()
    _install_signals()
    rd = RunDir(run_dir)
    rd.save_config(cfg)
    tr = cfg.train
    device = "cuda"
    torch.manual_seed(int(cfg.seed))
    model = build_model(cfg.model)
    meta = {"model": resolve(cfg.model), "params": count_params(model), "flops": count_flops(model), "name": cfg.name}
    trainer = Trainer(model, tr, device)
    replay = ReplayBuffer(tr.capacity, device, tr.value_lambda, tr.dedup, tr.dedup_new_weight, dict(tr.window), int(cfg.seed))
    version, elapsed0 = 0, 0.0
    ingested: set[str] = set()
    restore_total = None
    if rd.ckpt_path.exists():
        ck = torch.load(rd.ckpt_path, map_location=device, weights_only=False)
        trainer.load_state_dict(ck["trainer"])
        version, elapsed0 = ck["version"], ck["elapsed"]
        # cumulative sample count (drives the train/generate ratio and the window); see run_local
        restore_total = int(ck.get("replay_total", trainer.samples_seen / tr.reuse + tr.min_samples))
        print(f"[trainer] resume step {trainer.step} version {version}", flush=True)
    if rd.latest_version() is None or rd.latest_version() < version or not rd.model_path(version).exists():
        rd.publish_model(version, trainer.ema_state(), {**meta, "step": trainer.step})
    budget = 60.0 * (minutes if minutes is not None else float(cfg.run.minutes))
    t_start = time.time() - elapsed0
    last_scan = last_ckpt = last_log = 0.0
    acc, acc_n = {}, 0
    from torch.utils.tensorboard import SummaryWriter

    tb = SummaryWriter(str(rd.root / "tb" / "trainer"))

    def checkpoint():
        atomic_torch_save({"trainer": trainer.state_dict(), "version": version, "elapsed": time.time() - t_start, "replay_total": replay.total}, rd.ckpt_path)

    while not _stop(rd):
        now = time.time()
        if now - t_start >= budget:
            break
        if now - last_scan > 30:
            new = [(p, n) for p, _, _, n in rd.list_shards() if str(p) not in ingested]
            for p, _n in new:
                try:
                    replay.add(as_samples(np.load(p)))
                    ingested.add(str(p))
                except (OSError, ValueError) as e:  # half-visible file on some filesystems
                    print(f"[trainer] skip {p}: {e}", flush=True)
            if restore_total is not None:  # after re-ingesting the surviving shards once
                replay.total = max(replay.total, restore_total)
                print(f"[trainer] replay total restored to {replay.total}", flush=True)
                restore_total = None
            last_scan = now
        target = tr.reuse * max(0, replay.total - tr.min_samples)
        if trainer.samples_seen >= target or replay.size == 0:
            time.sleep(1.0)
            continue
        for _ in range(16):
            if trainer.samples_seen >= target:
                break
            parts = trainer.train_step(replay.sample(int(tr.batch_size)))
            for k, v in parts.items():
                acc[k] = acc.get(k, 0.0) + v
            acc_n += 1
            if trainer.step % int(tr.publish_every) == 0:
                version += 1
                rd.publish_model(version, trainer.ema_state(), {**meta, "step": trainer.step, "samples": replay.total, "elapsed": time.time() - t_start})
        if now - last_log > float(cfg.run.log_seconds) and acc_n:
            rec = {"kind": "trainer", "step": trainer.step, "version": version, "replay_total": replay.total, "window": replay.window(), **{f"loss/{k}": float(v) / acc_n for k, v in acc.items()}}
            rd.log_metrics(rec)
            for k, v in rec.items():
                if isinstance(v, (int, float)):
                    tb.add_scalar(k, v, trainer.step)
            print(f"[trainer] step {trainer.step} v{version} replay {replay.total} win {replay.window()} pol {rec.get('loss/policy', 0):.3f} val {rec.get('loss/value', 0):.3f}", flush=True)
            acc, acc_n, last_log = {}, 0, now
        if now - last_ckpt > 60.0 * float(cfg.run.checkpoint_minutes):
            checkpoint()
            last_ckpt = now
    version += 1
    rd.publish_model(version, trainer.ema_state(), {**meta, "step": trainer.step, "samples": replay.total, "elapsed": time.time() - t_start})
    checkpoint()
    done = time.time() - t_start >= budget
    print(f"[trainer] exit ({'budget reached' if done else 'signal'}) step {trainer.step}", flush=True)
    if done:
        (rd.root / "DONE").write_text(str(trainer.step))
    return 0 if done else EXIT_RESUBMIT


# ----------------------------------------------------------------------------------- selfplay
def _load_published(rd: RunDir, version: int) -> dict:
    for _ in range(20):
        try:
            return torch.load(rd.model_path(version), map_location="cpu", weights_only=False)["state_dict"]
        except (OSError, EOFError, RuntimeError):
            time.sleep(1.0)
    raise RuntimeError(f"cannot load model {version}")


def selfplay_role(cfg, run_dir: str, worker_id: str | None = None, minutes: float | None = None) -> int:
    _setup_torch()
    _install_signals()
    rd = RunDir(run_dir)
    sp = cfg.selfplay
    while rd.latest_version() is None and not _stop(rd):
        print("[selfplay] waiting for the trainer to publish a model", flush=True)
        _sleep(rd, 10)
    version = rd.latest_version()
    model = build_model(cfg.model)
    model.load_state_dict(_load_published(rd, version))
    gpg, G = int(sp.games_per_group), int(sp.n_groups)
    runner = InferenceRunner(model, "cuda", max_batch=gpg, bucket=int(sp.infer_bucket), compile=bool(sp.infer_compile))
    threads = int(sp.threads) if int(sp.threads) > 0 else max(1, available_threads() - 2)
    seed = (hash(worker_id or "") ^ int(time.time())) & 0xFFFFFFFF
    engine = _engine.SelfPlayEngine(dict(cfg.search), gpg, G, threads, int(sp.cache_log2), seed)
    engine.set_model_version(version)
    writer = ShardWriter(rd.worker_dir(worker_id), int(sp.shard_samples))
    hin = [pinned((gpg, 2), torch.int64) for _ in range(G)]
    hout = [pinned((gpg, 11), torch.float32) for _ in range(G)]
    hin_np = [h.numpy() for h in hin]
    hout_np = [h.numpy() for h in hout]
    n, ev, used = [0] * G, [None] * G, [version] * G
    for g in range(G):
        n[g] = engine.step(g, None, version, hin_np[g])
        ev[g] = runner.launch(hin[g], hout[g], n[g])
    t0 = last_poll = last_log = time.time()
    budget = 60.0 * minutes if minutes else float("inf")
    it = 0
    print(f"[selfplay] {worker_id} v{version} threads {threads} games {gpg * G}", flush=True)
    done_seen = (rd.root / "DONE").exists()
    while not _stop(rd) and time.time() - t0 < budget and not done_seen:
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
            writer.add(s_raw, g_raw, version)
        now = time.time()
        if now - last_poll > 30:
            done_seen = (rd.root / "DONE").exists()  # polled, not stat'ed every step (shared filesystem)
            lv = rd.latest_version()
            if lv is not None and lv > version:
                try:
                    sd = _load_published(rd, lv)
                    for e in ev:
                        if e is not None:
                            e.synchronize()
                    runner.load_state_dict(sd)
                    version = lv
                    engine.set_model_version(version)
                except RuntimeError as e:
                    print(f"[selfplay] reload failed: {e}", flush=True)
            last_poll = now
        if now - last_log > 60:
            st = engine.stats(True)
            dt = now - last_log if last_log != t0 else now - t0
            print(f"[selfplay] v{version} {st['games'] / dt:.0f} g/s {st['nn_requests'] / dt / 1e3:.0f}k ev/s plies {st['plies'] / max(1, st['games']):.1f}", flush=True)
            last_log = now
    for e in ev:
        if e is not None:
            e.synchronize()
    s_raw, g_raw = engine.drain()
    writer.add(s_raw, g_raw, version)
    writer.flush(version)
    done = (rd.root / "DONE").exists() or time.time() - t0 >= budget
    return 0 if done else EXIT_RESUBMIT


# ---------------------------------------------------------------------------------- evaluator
def evaluator_role(cfg, run_dir: str, every: int = 1, poll: float = 60.0) -> int:
    from .run_local import evaluate_model, flat_eval

    _setup_torch()
    _install_signals()
    rd = RunDir(run_dir)
    sets = load_sets(cfg.run.eval_sets)
    done_versions = {int(p.stem.split("_")[1]) for p in (rd.root / "eval").glob("eval_*.json")}
    runner = None
    while not _stop(rd):
        lv = rd.latest_version()
        if lv is not None and lv not in done_versions and (lv % every == 0 or (rd.root / "DONE").exists()):
            ck = torch.load(rd.model_path(lv), map_location="cpu", weights_only=False)
            if runner is None:
                m = build_model(cfg.model)
                m.load_state_dict(ck["state_dict"])
                runner = InferenceRunner(m, "cuda", max_batch=1024, bucket=256, compile=False)
            else:
                runner.load_state_dict(ck["state_dict"])
            res = evaluate_model(runner, sets, cfg.run, threads=max(1, min(8, available_threads() - 1)))
            flat = flat_eval(res)
            meta = ck["meta"]
            rec = {"kind": "eval", "version": lv, "step": meta.get("step"), "elapsed": meta.get("elapsed", 0.0), "samples": meta.get("samples", 0), **flat}
            rd.log_metrics(rec)
            (rd.root / "eval" / f"eval_{lv:06d}.json").write_text(json.dumps({"rec": rec, "detail": res}, indent=1, default=float))
            print(f"[evaluator] v{lv} " + " ".join(f"{k}={v:.4f}" for k, v in flat.items() if k.count('/') == 1 and 'weak' in k), flush=True)
            done_versions.add(lv)
        if (rd.root / "DONE").exists() and lv in done_versions:
            return 0
        _sleep(rd, poll)
    return EXIT_RESUBMIT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=["trainer", "selfplay", "evaluator"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--minutes", type=float, default=None)
    ap.add_argument("--worker-id", default=None)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--poll", type=float, default=60.0, help="evaluator: seconds between checks for a new model")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_intermixed_args()  # allow key=value overrides after --options
    cfg = load_config(a.config, parse_overrides(a.overrides))
    run_dir = a.run_dir or f"runs/{cfg.name}"
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    if a.role == "trainer":
        code = trainer_role(cfg, run_dir, a.minutes)
    elif a.role == "selfplay":
        code = selfplay_role(cfg, run_dir, a.worker_id, a.minutes)
    else:
        code = evaluator_role(cfg, run_dir, a.every, a.poll)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
