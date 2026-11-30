"""Deployment-budget comparison on CPU (ONNX Runtime with 1 thread ≈ browser WebAssembly).

1. accuracy: for each model and time budget, a time-limited search on solver-labelled positions
   → value-preserving move rate (the "strongest at fixed time per move" metric);
2. matches: round-robin between models at a fixed time per move from all 2-ply openings,
   both colours.

  python -m alphafour.tournament --models runs/a/models/model_000400.pt runs/b/models/model_000300.pt \
      --ms 100 500 --positions 400 --matches --out docs/results/tournament.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import tempfile
import time
from pathlib import Path

import numpy as np

_SESS: dict = {}


def _session(onnx_path: str):
    import onnxruntime as ort

    if onnx_path not in _SESS:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        _SESS[onnx_path] = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    return _SESS[onnx_path]


def timed_search(onnx_path: str, board, ms: float, leaves: int = 8, c_init: float = 2.0):
    from . import _engine

    sess = _session(onnx_path)
    s = _engine.Searcher({"c_init": c_init}, seed=0)
    s.set_board(board)
    s.begin(10**6)
    buf = np.zeros((leaves, 2), np.int64)
    deadline = time.perf_counter() + ms / 1000.0
    first = True
    while (first or time.perf_counter() < deadline) and not s.done():
        n = s.gather(leaves, buf)
        if n:
            planes = _engine.encode_planes(buf[:n])
            s.apply(sess.run(None, {"planes": planes})[0])
        first = False
    return s.best_move(0.0), s.info()["root_n"]


def _acc_job(args):
    from . import _engine

    onnx_path, ms, boards = args
    out = []
    for p, m in boards:
        col, n = timed_search(onnx_path, _engine.Board.from_parts(int(p), int(m)), ms)
        out.append((col, n))
    return out


def _game_job(args):
    from . import _engine

    paths, ms, opening = args  # paths[0] plays first
    b = _engine.Board()
    for c in opening:
        b.play(c)
    while not b.is_terminal():
        col, _ = timed_search(paths[b.ply % 2], b, ms)  # paths[0] is the first player
        b.play(col)
    return b.outcome()


def _solver_move(solver, b):
    """Strongest move: best exact score, centre-first tie-break."""
    sc = solver.analyze(b)
    return max((c for c in range(7) if sc[c] is not None), key=lambda c: (sc[c], -abs(c - 3)))


def _vs_solver_job(args):
    """Agent vs perfect solver from an opening; returns (theoretical result for the agent, actual)."""
    from . import _engine

    path, ms, opening, agent_first, book = args
    solver = _engine.Solver(tt_log2=22, n_threads=1, book=book)
    b = _engine.Board()
    for c in opening:
        b.play(c)
    agent_side = 0 if agent_first else 1  # 0 = first player
    # theoretical value for the agent at the start position
    v = solver.solve(b, True) if not b.is_terminal() else 0
    stm_is_agent = (b.ply % 2) == agent_side
    theory = v if stm_is_agent else -v
    while not b.is_terminal():
        if (b.ply % 2) == agent_side:
            col, _ = timed_search(path, b, ms)
        else:
            col = _solver_move(solver, b)
        b.play(col)
    o = b.outcome()  # +1 first wins
    actual = 0 if o == 0 else (1 if (o == 1) == agent_first else -1)
    return theory, actual


def export_all(model_files, tmp):
    from .export import export_onnx, load_model_file

    out = []
    for f in model_files:
        if f.endswith(".onnx"):  # an exported model as shipped (e.g. web/models/alphafour.onnx + model.json)
            meta = Path(f).with_name("model.json")
            out.append((f, f, json.loads(meta.read_text())["model"] if meta.exists() else None))
            continue
        model, arch, ck = load_model_file(f)
        p = os.path.join(tmp, f"{Path(f).parent.parent.name}_{Path(f).stem}.onnx")
        export_onnx(model, p, check=False)
        out.append((f, p, arch))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--ms", nargs="+", type=float, default=[100, 500])
    ap.add_argument("--eval-set", default="data/eval/selfplay.npz")
    ap.add_argument("--positions", type=int, default=400)
    ap.add_argument("--matches", action="store_true")
    ap.add_argument("--match-ms", type=float, default=100)
    ap.add_argument("--vs-solver", action="store_true", help="games vs the perfect solver from all 2-ply openings")
    ap.add_argument("--book", default=None, help="opening book for the solver side (data/books/*.af4b)")
    ap.add_argument("--workers", type=int, default=max(1, len(os.sched_getaffinity(0)) - 1))
    ap.add_argument("--out", default="docs/results/tournament.json")
    a = ap.parse_args()
    from .evaluate import EvalSet, load_sets, move_metrics

    tmp = tempfile.mkdtemp()
    models = export_all(a.models, tmp)
    sets = load_sets([a.eval_set])
    es = EvalSet("pooled", np.concatenate([s.boards for s in sets]), np.concatenate([s.scores for s in sets]))
    rng = np.random.default_rng(0)
    if len(es) > a.positions:
        es = es.subset(rng.choice(len(es), a.positions, replace=False))
    results = {"accuracy": {}, "matches": {}}
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers) as pool:
        for f, path, arch in models:
            for ms in a.ms:
                chunks = np.array_split(es.boards, a.workers * 4)
                t = time.time()
                res = [x for part in pool.map(_acc_job, [(path, ms, c) for c in chunks if len(c)]) for x in part]
                cols = np.array([c for c, _ in res])
                m = move_metrics(es, cols)
                m["mean_visits"] = float(np.mean([n for _, n in res]))
                results["accuracy"][f"{f}@{ms:.0f}ms"] = m
                print(f"[acc] {Path(f).parent.parent.name}/{Path(f).stem} {ms:.0f} ms: weak {m['weak_acc']:.4f} strict {m['strict_acc']:.4f} visits {m['mean_visits']:.0f} ({time.time()-t:.0f}s)", flush=True)
        if a.matches and len(models) > 1:
            openings = [(i, j) for i in range(7) for j in range(7)]
            for (fa, pa, _), (fb, pb, _) in itertools.combinations(models, 2):
                jobs = [((pa, pb), a.match_ms, o) for o in openings] + [((pb, pa), a.match_ms, o) for o in openings]
                outs = pool.map(_game_job, jobs)
                score = {"a_wins": 0, "b_wins": 0, "draws": 0}
                for (paths, _, _), o in zip(jobs, outs):
                    a_first = paths[0] == pa
                    if o == 0:
                        score["draws"] += 1
                    elif (o == 1) == a_first:
                        score["a_wins"] += 1
                    else:
                        score["b_wins"] += 1
                key = f"{fa} vs {fb} @{a.match_ms:.0f}ms"
                results["matches"][key] = score
                print(f"[match] {key}: {score}", flush=True)
        if a.vs_solver:
            openings = [(i, j) for i in range(7) for j in range(7)]
            for f, path, _ in models:
                jobs = [(path, a.match_ms, o, first, a.book) for o in openings for first in (True, False)]
                outs = pool.map(_vs_solver_job, jobs)
                kept = sum(1 for th, ac in outs if ac >= th)
                lost = sum(1 for th, ac in outs if ac < th)
                key = f"{f} vs solver @{a.match_ms:.0f}ms"
                results.setdefault("vs_solver", {})[key] = {"games": len(outs), "result_kept": kept, "result_dropped": lost, "detail": outs}
                print(f"[vs-solver] {key}: kept the theoretical result in {kept}/{len(outs)} games", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=1, default=float))


if __name__ == "__main__":
    main()
