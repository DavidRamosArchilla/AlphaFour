"""Evaluation against the perfect solver.

An eval set holds positions (int64 [N, 2] pos/mask) and exact per-column solver scores
(int8 [N, 7], -128 = full column). Metrics:
  weak_acc   chosen move keeps the game-theoretic result (win/draw/loss), on positions where
             not every move has the same result ("non-trivial")
  strict_acc chosen move has the best exact score (fastest win / slowest loss), non-trivial only
  value_acc  argmax of the W/D/L head equals the true result of the position
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import _engine

ILLEGAL = -128


@dataclass
class EvalSet:
    name: str
    boards: np.ndarray  # int64 [N, 2]
    scores: np.ndarray  # int8 [N, 7]

    def __post_init__(self):
        s = self.scores.astype(np.int32)
        legal = s != ILLEGAL
        masked = np.where(legal, s, -999)
        self.best = masked.max(1)
        self.cls = np.sign(self.best)
        mcls = np.where(legal, np.sign(s), 9)
        self.nontrivial_weak = np.array([len(set(r[r != 9])) > 1 for r in mcls])
        self.nontrivial_strict = np.array([len(set(r[l])) > 1 for r, l in zip(s, legal)])
        self.legal = legal

    def __len__(self):
        return len(self.boards)

    def subset(self, idx) -> "EvalSet":
        return EvalSet(self.name, self.boards[idx], self.scores[idx])


def load_sets(paths) -> list[EvalSet]:
    sets = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        z = np.load(p)
        names = sorted({k.split("/")[0] for k in z.files if k.endswith("/boards")})
        for n in names:
            sets.append(EvalSet(f"{p.stem}/{n}", z[f"{n}/boards"], z[f"{n}/scores"]))
    return sets


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def move_metrics(es: EvalSet, chosen: np.ndarray) -> dict:
    idx = np.arange(len(es))
    ok_col = (chosen >= 0) & (chosen < 7)
    sc = np.where(ok_col, es.scores[idx, np.clip(chosen, 0, 6)].astype(np.int32), ILLEGAL)
    weak_ok = (np.sign(sc) == es.cls) & (sc != ILLEGAL)
    strict_ok = sc == es.best
    nw, ns = es.nontrivial_weak, es.nontrivial_strict
    kw, kn = int(weak_ok[nw].sum()), int(nw.sum())
    ks, kns = int(strict_ok[ns].sum()), int(ns.sum())
    return {
        "weak_acc": kw / max(1, kn),
        "weak_err": 1 - kw / max(1, kn),
        "weak_ci": wilson(kw, kn),
        "strict_acc": ks / max(1, kns),
        "n_weak": kn,
        "n_strict": kns,
    }


def value_metrics(es: EvalSet, wdl: np.ndarray) -> dict:
    true = np.where(es.cls > 0, 0, np.where(es.cls == 0, 1, 2))
    pred = wdl.argmax(1)
    p_true = wdl[np.arange(len(es)), true].clip(1e-6, 1)
    return {"value_acc": float((pred == true).mean()), "value_ce": float(-np.log(p_true).mean())}


def eval_raw(evaluate_fn, sets: list[EvalSet]) -> dict:
    """evaluate_fn: int64 [N, 2] → float32 [N, 11] network rows."""
    out = {}
    for es in sets:
        rows = evaluate_fn(es.boards)
        pol = np.where(es.legal, rows[:, :7], -1e9)
        chosen = pol.argmax(1)
        m = move_metrics(es, chosen)
        m.update(value_metrics(es, rows[:, 7:10]))
        out[es.name] = m
    return out


def eval_search(evaluate_fn, sets: list[EvalSet], visits: int, max_positions: int = 1000, config: dict | None = None, threads: int = 4, seed: int = 0) -> dict:
    out = {}
    cfg = {"full_visits": visits, "fast_visits": visits, "p_full": 1.0, "dirichlet_eps": 0.0, "temp_plies": 0, "temperature": 0.0, "prefix_prob": 0.0}
    cfg.update(config or {})
    for es in sets:
        sub = es if len(es) <= max_positions else es.subset(np.random.default_rng(seed).choice(len(es), max_positions, replace=False))
        eng = _engine.AnalysisEngine(cfg, n_threads=threads, cache_log2=18, seed=seed)
        eng.load(np.ascontiguousarray(sub.boards), visits)
        buf = np.zeros((len(sub), 2), np.int64)
        res = None
        for _ in range(100000):
            n = eng.step(res, 0, buf)
            if eng.is_done():
                break
            res = evaluate_fn(buf[:n]) if n > 0 else np.zeros((0, 11), np.float32)
        r = eng.results()
        m = move_metrics(sub, r["best"].astype(np.int64))
        m.update(value_metrics(sub, r["wdl"]))
        out[es.name] = m
    return out


def summarize(metrics: dict, key: str = "weak_acc") -> float:
    vals = [v[key] for v in metrics.values() if v.get("n_weak", 1) > 0]
    return float(np.mean(vals)) if vals else float("nan")
