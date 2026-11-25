#!/usr/bin/env python
"""Build solver-labelled evaluation sets (exact per-column scores).

  python scripts/make_eval_sets.py pons   --pons-dir data/raw/pons [--hard]
  python scripts/make_eval_sets.py random --n 4000 --min-ply 8 --max-ply 36
  python scripts/make_eval_sets.py games  --runs runs/X runs/Y --n 2500 --min-ply 12   (self-play positions)
  python scripts/make_eval_sets.py critical --inputs data/eval/random.npz data/eval/selfplay.npz

Outputs data/eval/<name>.npz with arrays "<subset>/boards" (int64 [N,2]) and "<subset>/scores"
(int8 [N,7], -128 = full column).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from alphafour import _engine
from alphafour.evaluate import EvalSet, load_sets
from alphafour.records import as_games

OUT = Path("data/eval")


def label(solver, boards: np.ndarray, chunk: int = 512) -> np.ndarray:
    out = []
    t = time.time()
    for i in range(0, len(boards), chunk):
        out.append(solver.analyze_batch(np.ascontiguousarray(boards[i : i + chunk]), False))
        print(f"  labelled {min(i + chunk, len(boards))}/{len(boards)} ({time.time() - t:.0f}s)", flush=True)
    return np.concatenate(out) if out else np.zeros((0, 7), np.int8)


def boards_from_moves(lines):
    bs = []
    for m in lines:
        b = _engine.Board(m)
        bs.append((b.pos, b.mask))
    return np.array(bs, dtype=np.int64).reshape(-1, 2)


def cmd_pons(a, solver):
    names = ["Test_L3_R1", "Test_L2_R1", "Test_L2_R2", "Test_L1_R1", "Test_L1_R2"] + (["Test_L1_R3"] if a.hard else [])
    arrays = {}
    for n in names:
        p = Path(a.pons_dir) / n
        lines = [ln.split()[0] for ln in p.read_text().splitlines() if ln.strip()]
        b = boards_from_moves(lines)
        print(f"{n}: {len(b)} positions")
        arrays[f"{n[5:]}/boards"] = b
        arrays[f"{n[5:]}/scores"] = label(solver, b)
    np.savez_compressed(OUT / "pons.npz", **arrays)


def random_positions(rng, n, min_ply, max_ply):
    seen = set()
    out = []
    while len(out) < n:
        b = _engine.Board()
        target = int(rng.integers(min_ply, max_ply + 1))
        ok = True
        while b.ply < target:
            m = int(rng.choice(b.legal_moves()))
            b.play(m)
            if b.is_terminal():
                ok = False
                break
        if not ok or b.can_win_next():
            continue
        k = b.canonical_key()
        if k in seen:
            continue
        seen.add(k)
        out.append((b.pos, b.mask))
    return np.array(out, dtype=np.int64)


def cmd_random(a, solver):
    rng = np.random.default_rng(a.seed)
    b = random_positions(rng, a.n, a.min_ply, a.max_ply)
    print(f"random: {len(b)} positions")
    np.savez_compressed(OUT / "random.npz", **{"all/boards": b, "all/scores": label(solver, b)})


def sample_game_positions(run: str, n: int, min_ply: int, last_frac: float, rng, seen: set):
    files = sorted(Path(run).glob("selfplay/*/g_*.npy"), key=lambda f: f.stat().st_mtime)
    files = files[int(len(files) * (1 - last_frac)):]
    games = np.concatenate([as_games(np.load(f)) for f in files]) if files else np.zeros(0)
    print(f"{len(games)} recent games in {run}")
    out = []
    for gi in rng.permutation(len(games)):
        g = games[gi]
        n_pl = int(g["n_plies"])
        if n_pl <= min_ply:
            continue
        ply = int(rng.integers(min_ply, n_pl))
        b = _engine.Board()
        for m in g["moves"][:ply]:
            b.play(int(m))
        if b.is_terminal() or b.can_win_next():
            continue
        k = b.canonical_key()
        if k in seen:
            continue
        seen.add(k)
        out.append((b.pos, b.mask))
        if len(out) >= n:
            break
    return np.array(out, dtype=np.int64).reshape(-1, 2)


def cmd_games(a, solver):
    """Positions from recent self-play games of one or more runs (realistic distribution); one
    subset per run, merged into data/eval/<name>.npz (existing subsets are kept)."""
    rng = np.random.default_rng(a.seed)
    path = OUT / f"{a.name}.npz"
    arrays = dict(np.load(path)) if path.exists() else {}
    seen = set()
    for run in a.runs:
        b = sample_game_positions(run, a.n, a.min_ply, a.last_frac, rng, seen)
        sub = Path(run).name
        print(f"{sub}: {len(b)} positions")
        arrays[f"{sub}/boards"] = b
        arrays[f"{sub}/scores"] = label(solver, b)
        np.savez_compressed(path, **arrays)


def cmd_critical(a, solver):
    """Positions where exactly one move keeps the game-theoretic result."""
    arrays = {}
    for es in load_sets(a.inputs):
        s = es.scores.astype(np.int32)
        keep = []
        for i in range(len(es)):
            legal = es.legal[i]
            good = (np.sign(s[i]) == es.cls[i]) & legal
            if good.sum() == 1 and legal.sum() > 1:
                keep.append(i)
        keep = np.array(keep, dtype=np.int64)
        name = es.name.replace("/", "_")
        print(f"{es.name}: {len(keep)} critical positions")
        arrays[f"{name}/boards"] = es.boards[keep]
        arrays[f"{name}/scores"] = es.scores[keep]
    np.savez_compressed(OUT / "critical.npz", **arrays)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pons", "random", "games", "critical"])
    ap.add_argument("--pons-dir", default="data/raw/pons")
    ap.add_argument("--hard", action="store_true")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--min-ply", type=int, default=8)
    ap.add_argument("--max-ply", type=int, default=36)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--last-frac", type=float, default=0.3)
    ap.add_argument("--name", default="selfplay")
    ap.add_argument("--inputs", nargs="*", default=[])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tt-log2", type=int, default=26)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    solver = _engine.Solver(tt_log2=a.tt_log2, n_threads=a.threads)
    {"pons": cmd_pons, "random": cmd_random, "games": cmd_games, "critical": cmd_critical}[a.cmd](a, solver)


if __name__ == "__main__":
    main()
