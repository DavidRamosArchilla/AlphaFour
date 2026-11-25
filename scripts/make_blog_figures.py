#!/usr/bin/env python
"""Figures and results for the blog (web/blog/img/*.png, web/blog/results.json).

  python scripts/make_blog_figures.py --runs runs/local_resnet_s runs/local_transformer_s \
      [--transformer-model runs/local_transformer_s/models/model_000123.pt] \
      [--tournament docs/results/tournament.json] [--probe runs/probe_local/results.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path("web/blog/img")
COLORS = {"resnet": "#1f5fbf", "transformer": "#e23b3b", "hybrid": "#2e9d5b"}


def family(cfg_model) -> str:
    s = json.dumps(cfg_model)
    return "transformer" if "transformer" in s else "hybrid" if "hybrid" in s else "resnet"


def load_run(d: Path):
    import yaml

    evals = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines() if '"kind": "eval"' in l]
    trains = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines() if '"kind": "train"' in l]
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    return {"name": d.name, "evals": evals, "trains": trains, "model": cfg.get("model"), "family": family(cfg.get("model"))}


def curves(runs, keys=("raw/weak_acc", "mcts64/weak_acc")):
    fig, axes = plt.subplots(1, len(keys), figsize=(10, 3.6))
    for ax, k in zip(axes, keys):
        for r in runs:
            xs = [e["elapsed"] / 60 for e in r["evals"]]
            ys = [100 * e.get(k, np.nan) for e in r["evals"]]
            ax.plot(xs, ys, marker="o", ms=3, color=COLORS[r["family"]], label=f"{r['name']}")
        ax.set_title({"raw/weak_acc": "network alone", "mcts64/weak_acc": "network + 64 simulations"}.get(k, k))
        ax.set_xlabel("training time (minutes, RTX 4060)")
        ax.set_ylabel("value-preserving moves (%)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "curves.png", dpi=140)
    plt.close(fig)


def relbias(model_path: str):
    import torch

    sd = torch.load(model_path, map_location="cpu", weights_only=False)["state_dict"]
    rels = [(k, v.numpy()) for k, v in sd.items() if k.endswith("attn.rel")]
    if not rels:
        return
    L, H = len(rels), rels[0][1].shape[0]
    fig, axes = plt.subplots(L, H, figsize=(1.6 * H, 1.35 * L))
    axes = np.atleast_2d(axes)
    for i, (_, t) in enumerate(rels):
        for h in range(H):
            m = t[h].reshape(11, 13)[::-1]  # Δrow up = row above
            v = np.abs(m).max() or 1
            axes[i, h].imshow(m, cmap="RdBu_r", vmin=-v, vmax=v)
            axes[i, h].set_xticks([])
            axes[i, h].set_yticks([])
            if h == 0:
                axes[i, h].set_ylabel(f"layer {i + 1}", fontsize=8)
            if i == 0:
                axes[i, h].set_title(f"head {h + 1}", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "relbias.png", dpi=140)
    plt.close(fig)


def time_plot(tournament: str):
    d = json.loads(Path(tournament).read_text())["accuracy"]
    series = {}
    for key, m in d.items():
        name, ms = key.rsplit("@", 1)
        series.setdefault(name, []).append((float(ms[:-2]), 100 * m["weak_acc"]))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for name, pts in series.items():
        pts.sort()
        fam = "transformer" if "transformer" in name else "hybrid" if "hybrid" in name else "resnet"
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=COLORS[fam], label=Path(name).parent.parent.name)
    ax.set_xscale("log")
    ax.set_xlabel("thinking time per move (ms, 1 CPU core)")
    ax.set_ylabel("value-preserving moves (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "time.png", dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=[])
    ap.add_argument("--transformer-model", default=None)
    ap.add_argument("--tournament", default=None)
    ap.add_argument("--probe", default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    runs = [load_run(Path(r)) for r in a.runs if (Path(r) / "metrics.jsonl").exists()]
    res = {"runs": []}
    if runs:
        curves(runs)
        for r in runs:
            last = r["evals"][-1]
            gps = [t["games_s"] for t in r["trains"]]
            res["runs"].append({
                "name": r["name"], "family": r["family"], "minutes": last["elapsed"] / 60, "games": last["games"],
                "games_per_s": float(np.mean(gps)) if gps else None,
                "evals_per_s": float(np.mean([t["evals_s"] for t in r["trains"]])) if r["trains"] else None,
                **{k: last.get(k) for k in last if k.count("/") == 1},
                "per_set": {k: v for k, v in last.items() if k.count("/") == 2},
            })
    if a.transformer_model:
        relbias(a.transformer_model)
    if a.tournament and Path(a.tournament).exists():
        time_plot(a.tournament)
        res["tournament"] = json.loads(Path(a.tournament).read_text())
    if a.probe and Path(a.probe).exists():
        res["probe"] = json.loads(Path(a.probe).read_text())
    Path("web/blog/results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["runs"], indent=1, default=float)[:2000])


if __name__ == "__main__":
    main()
