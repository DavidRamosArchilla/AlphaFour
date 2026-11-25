#!/usr/bin/env python
"""Aggregate evaluation metrics of several runs into tables and plots.

  python scripts/collect_results.py runs/e1_* --out docs/results/e1
  python scripts/collect_results.py runs/local_resnet_s runs/local_transformer_s --out docs/results/local

Runs whose names differ only by a trailing `_s<seed>` are grouped (mean ± std).
Outputs: <out>/summary.md, summary.json, weak_acc_vs_hours.png, weak_acc_vs_games.png
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_run(d: Path):
    evals, trains = [], []
    p = d / "metrics.jsonl"
    if not p.exists():
        return None
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        (evals if r.get("kind") == "eval" else trains).append(r)
    cfg = {}
    if (d / "config.yaml").exists():
        import yaml

        cfg = yaml.safe_load((d / "config.yaml").read_text())
    return {"name": d.name, "evals": evals, "trains": [t for t in trains if t.get("kind") == "train"], "config": cfg}


def group_name(name: str) -> str:
    return re.sub(r"_s\d+$", "", name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--metrics", nargs="*", default=["raw/weak_acc", "mcts64/weak_acc", "mcts256/weak_acc", "raw/strict_acc", "raw/value_acc"])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [r for r in (read_run(Path(p)) for p in a.runs if Path(p).is_dir()) if r and r["evals"]]
    groups = defaultdict(list)
    for r in runs:
        groups[group_name(r["name"])].append(r)
    summary = {}
    for g, rs in sorted(groups.items()):
        finals = {m: [r["evals"][-1].get(m) for r in rs if r["evals"][-1].get(m) is not None] for m in a.metrics}
        best = {m: [max(e.get(m, float("nan")) for e in r["evals"]) for r in rs] for m in a.metrics}
        hours = [r["evals"][-1].get("elapsed", 0) / 3600 for r in rs]
        games = [r["evals"][-1].get("games", 0) for r in rs]
        thr = [np.mean([t["games_s"] for t in r["trains"][-20:]]) if r["trains"] else float("nan") for r in rs]
        model = rs[0]["config"].get("model", "?")
        summary[g] = {
            "model": model,
            "seeds": len(rs),
            "hours": float(np.mean(hours)),
            "games": float(np.mean(games)),
            "games_per_s": float(np.nanmean(thr)),
            **{f"final {m}": (float(np.mean(v)), float(np.std(v))) for m, v in finals.items() if v},
            **{f"best {m}": (float(np.mean(v)), float(np.std(v))) for m, v in best.items() if v},
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    cols = [m for m in a.metrics if any(f"final {m}" in s for s in summary.values())]
    lines = ["| run | seeds | hours | games | games/s | " + " | ".join(f"final {c}" for c in cols) + " |", "|---" * (5 + len(cols)) + "|"]
    for g, s in summary.items():
        vals = []
        for c in cols:
            v = s.get(f"final {c}")
            vals.append("–" if v is None else (f"{100*v[0]:.2f}%" + (f" ± {100*v[1]:.2f}" if s["seeds"] > 1 else "")))
        lines.append(f"| {g} | {s['seeds']} | {s['hours']:.1f} | {s['games']/1e6:.2f}M | {s['games_per_s']:.0f} | " + " | ".join(vals) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for xkey, fname, xlabel in (("elapsed", "weak_acc_vs_hours.png", "hours"), ("games", "weak_acc_vs_games.png", "self-play games (millions)")):
            fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
            for ax, metric in zip(axes, ["raw/weak_acc", "mcts64/weak_acc"]):
                for g, rs in sorted(groups.items()):
                    for i, r in enumerate(rs):
                        xs = np.array([e.get(xkey, 0) for e in r["evals"]], dtype=float)
                        xs = xs / 3600 if xkey == "elapsed" else xs / 1e6
                        ys = np.array([e.get(metric, np.nan) for e in r["evals"]], dtype=float)
                        ax.plot(xs, 100 * ys, label=g if i == 0 else None, alpha=0.85)
                ax.set_title(metric.replace("/", " · "))
                ax.set_xlabel(xlabel)
                ax.set_ylabel("value-preserving moves (%)")
                ax.grid(alpha=0.3)
            axes[0].legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(out / fname, dpi=130)
            plt.close(fig)
    except Exception as e:  # pragma: no cover
        print("plotting failed:", e)


if __name__ == "__main__":
    main()
