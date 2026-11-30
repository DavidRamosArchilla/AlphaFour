"""Run directory layout and atomic file helpers (safe on shared filesystems).

runs/<name>/
  config.yaml          resolved config
  selfplay/<worker>/   s_<ver>_<seq>_<n>.npy (samples) + g_<ver>_<seq>_<n>.npy (games)
  models/              model_<ver>.pt (EMA weights) + LATEST (text: version)
  ckpt/trainer.pt      full trainer state (resume)
  eval/                eval_<ver>.json
  tb/                  tensorboard
  metrics.jsonl        periodic metrics
"""

from __future__ import annotations

import json
import os
import re
import socket
import time
from pathlib import Path

import numpy as np
import torch
import yaml


def atomic_write_bytes(path: Path, data: bytes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{path.name}_{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_torch_save(obj, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{path.name}_{os.getpid()}"
    torch.save(obj, tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_np_save(arr: np.ndarray, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{path.name}_{os.getpid()}.npy"
    np.save(tmp, arr)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


SHARD_RE = re.compile(r"s_(\d+)_(\d+)_(\d+)\.npy$")


class RunDir:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        for sub in ("selfplay", "models", "ckpt", "eval", "tb"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    # config ---------------------------------------------------------------
    def save_config(self, cfg: dict):
        atomic_write_bytes(self.root / "config.yaml", yaml.safe_dump(dict(cfg), sort_keys=False).encode())

    # models ---------------------------------------------------------------
    def publish_model(self, version: int, state_dict: dict, meta: dict, keep_last: int = 5, keep_every: int = 20):
        atomic_torch_save({"version": version, "state_dict": state_dict, "meta": meta}, self.root / "models" / f"model_{version:06d}.pt")
        atomic_write_bytes(self.root / "models" / "LATEST", str(version).encode())
        # prune: keep the newest `keep_last` and every `keep_every`-th version (readers may still be
        # loading recent files, old ones are safe to delete)
        files = sorted((self.root / "models").glob("model_*.pt"))
        for f in files[:-keep_last]:
            try:
                v = int(f.stem.split("_")[1])
            except ValueError:
                continue
            if keep_every and v % keep_every != 0:
                f.unlink(missing_ok=True)

    def latest_version(self) -> int | None:
        p = self.root / "models" / "LATEST"
        if not p.exists():
            return None
        try:
            return int(p.read_text().strip())
        except ValueError:
            return None

    def model_path(self, version: int) -> Path:
        return self.root / "models" / f"model_{version:06d}.pt"

    # checkpoints ----------------------------------------------------------
    def stop_requested(self) -> bool:
        """A STOP file in the run dir asks every process of the run to checkpoint and exit with code 3
        (scripts/slurm/pack.sbatch writes it on the walltime signal, next to forwarding SIGUSR1)."""
        return (self.root / "STOP").exists()

    @property
    def ckpt_path(self) -> Path:
        return self.root / "ckpt" / "trainer.pt"

    # self-play shards -----------------------------------------------------
    def worker_dir(self, worker: str | None = None) -> Path:
        if worker is None:
            worker = f"{socket.gethostname()}-{os.environ.get('SLURM_JOB_ID', 'local')}-{os.getpid()}"
        d = self.root / "selfplay" / worker
        d.mkdir(parents=True, exist_ok=True)
        return d

    def list_shards(self) -> list[tuple[Path, int, int, int]]:
        """Sample shards, oldest first. Shards may disappear at any time (scripts/prune_shards.py):
        a file deleted between the glob and the stat is skipped; loaders must also expect it."""
        out = []
        for p in (self.root / "selfplay").glob("*/s_*.npy"):
            m = SHARD_RE.search(p.name)
            if not m:
                continue
            try:
                mtime = p.stat().st_mtime
            except FileNotFoundError:
                continue
            out.append((mtime, p, int(m.group(1)), int(m.group(2)), int(m.group(3))))
        out.sort(key=lambda t: (t[0], t[1].name))
        return [t[1:] for t in out]

    # metrics ----------------------------------------------------------------
    def log_metrics(self, rec: dict):
        rec = {"time": time.time(), **rec}
        with open(self.root / "metrics.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")


class ShardWriter:
    """Buffers drained records and writes shards atomically."""

    def __init__(self, directory: Path, shard_samples: int = 65536, max_seconds: float = 120.0):
        self.dir = Path(directory)
        self.shard_samples = shard_samples
        self.max_seconds = max_seconds
        self.samples: list[np.ndarray] = []
        self.games: list[np.ndarray] = []
        self.n = 0
        self.seq = 0
        self.last = time.time()
        existing = sorted(self.dir.glob("s_*.npy"))
        if existing:
            m = SHARD_RE.search(existing[-1].name)
            if m:
                self.seq = int(m.group(2)) + 1

    def add(self, samples_raw: np.ndarray, games_raw: np.ndarray, version: int):
        if len(samples_raw):
            self.samples.append(samples_raw)
            self.n += len(samples_raw)
        if len(games_raw):
            self.games.append(games_raw)
        if self.n >= self.shard_samples or (self.n > 0 and time.time() - self.last > self.max_seconds):
            self.flush(version)

    def flush(self, version: int):
        if self.n == 0 and not self.games:
            return
        s = np.concatenate(self.samples) if self.samples else np.zeros((0, 64), np.uint8)
        g = np.concatenate(self.games) if self.games else np.zeros((0, 64), np.uint8)
        name = f"{version:06d}_{self.seq:08d}_{len(s)}"
        atomic_np_save(g, self.dir / f"g_{name}.npy")
        atomic_np_save(s, self.dir / f"s_{name}.npy")  # samples last: readers key on s_*
        self.seq += 1
        self.samples, self.games, self.n = [], [], 0
        self.last = time.time()
