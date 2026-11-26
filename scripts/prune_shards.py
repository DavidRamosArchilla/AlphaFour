#!/usr/bin/env python
"""Delete the oldest self-play shards of runs, keeping the newest `--keep-samples` samples per run.

At H200 speed one S-tier run writes ~3 GB of shards per hour; training only uses the replay
window (a few million samples) and the probe / distillation read the most recent shards, so old
shards are dead weight on a shared filesystem. Game records (g_*) are deleted with their samples.

  python scripts/prune_shards.py runs/e1_resnet_s_s0 runs/e3_teacher_resnet_l --keep-samples 30000000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from alphafour.rundir import RunDir  # noqa: E402


def prune(run_dir: str, keep_samples: int, dry_run: bool = False) -> tuple[int, int]:
    shards = RunDir(run_dir).list_shards()  # oldest first (mtime)
    kept, freed, removed = 0, 0, 0
    for p, _v, _seq, n in reversed(shards):
        if kept < keep_samples:
            kept += n
            continue
        g = p.with_name("g_" + p.name[2:])
        for f in (p, g):
            if f.exists():
                freed += f.stat().st_size
                if not dry_run:
                    f.unlink()
        removed += 1
    return removed, freed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--keep-samples", type=int, default=30_000_000)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for r in a.runs:
        if not (Path(r) / "selfplay").is_dir():
            continue
        removed, freed = prune(r, a.keep_samples, a.dry_run)
        if removed:
            print(f"[prune] {r}: {'would remove' if a.dry_run else 'removed'} {removed} shards, {freed / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
