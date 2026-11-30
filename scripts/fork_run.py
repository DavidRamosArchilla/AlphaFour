#!/usr/bin/env python
"""Branch a run: copy its trainer checkpoint, latest model, metrics and newest self-play shards into
a new run dir, so that `run_local` resumes from there with different overrides (e.g. an LR decay or a
bigger replay window on top of a finished run). DONE/STOP/FAILED and the eval/tb history are not copied.

  python scripts/fork_run.py runs/e1_resnet_s_s0 runs/e5_anneal_resnet_s --keep-samples 20000000
  then: python -m alphafour.run_local --config ... --run-dir runs/e5_anneal_resnet_s run.minutes=<more> ...
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from alphafour.rundir import RunDir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--keep-samples", type=int, default=20_000_000, help="newest self-play samples to copy")
    a = ap.parse_args()
    src, dst = RunDir(a.src), Path(a.dst)
    if (dst / "ckpt" / "trainer.pt").exists():  # idempotent: a restarted slot line may fork again
        print(f"[fork] {dst} already forked")
        return
    for d in ("ckpt", "models", "selfplay/local", "eval"):
        (dst / d).mkdir(parents=True, exist_ok=True)
    for f in ("config.yaml", "metrics.jsonl"):
        if (src.root / f).exists():
            shutil.copy2(src.root / f, dst / f)
    v = src.latest_version()
    if v is not None:
        shutil.copy2(src.model_path(v), dst / "models" / src.model_path(v).name)
        (dst / "models" / "LATEST").write_text(str(v))
    got, n = 0, 0
    for p, _v, _seq, k in reversed(src.list_shards()):
        if got >= a.keep_samples:
            break
        for f in (p, p.with_name("g_" + p.name[2:])):
            if f.exists():
                shutil.copy2(f, dst / "selfplay" / "local" / f.name)
        got += k
        n += 1
    shutil.copy2(src.ckpt_path, dst / "ckpt" / "trainer.pt.tmp")  # last, atomically: marks the fork complete
    (dst / "ckpt" / "trainer.pt.tmp").rename(dst / "ckpt" / "trainer.pt")
    print(f"[fork] {a.src} -> {a.dst}: checkpoint, model v{v}, {n} shards ({got} samples)")


if __name__ == "__main__":
    main()
