#!/usr/bin/env python
"""Evaluate exported models (ONNX, or .pt exported on the fly) on the solver-labelled sets at a fixed
number of MCTS visits (so backend speed does not matter), and measure their 1-thread CPU latency.
Used to compare a shipped model (web/models/alphafour.onnx) with newly trained ones.

  python scripts/eval_onnx.py web/models/alphafour.onnx runs/e1_resnet_s_s0/models/model_005545.pt \
      --visits 64 256 --out docs/results/tournament_e1/fixed_visits.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from alphafour import _engine  # noqa: E402
from alphafour.evaluate import eval_raw, eval_search, load_sets  # noqa: E402

GROUPS = {"core": ("pons", "random"), "selfplay": ("selfplay",), "critical": ("critical",)}


def session(path: str, threads: int):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def latency_ms(path: str, batch: int, seconds: float = 2.0) -> float:
    sess = session(path, 1)
    rng = np.random.default_rng(0)
    boards = np.zeros((batch, 2), np.int64)
    for i in range(batch):  # random legal positions
        b = _engine.Board("", 1)
        for _ in range(rng.integers(0, 20)):
            moves = [c for c in b.legal_moves() if not b.is_winning_move(c)]
            if not moves:
                break
            b.play(int(rng.choice(moves)))
        boards[i] = (b.pos, b.mask)
    planes = _engine.encode_planes(boards)
    sess.run(None, {"planes": planes})
    t, it = time.perf_counter(), 0
    while time.perf_counter() - t < seconds:
        sess.run(None, {"planes": planes})
        it += 1
    return 1000 * (time.perf_counter() - t) / it / batch


def grouped(per_set: dict, key: str) -> dict:
    return {g: float(np.mean([m[key] for n, m in per_set.items() if n.split("/")[0] in pre])) for g, pre in GROUPS.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--visits", nargs="*", type=int, default=[64, 256])
    ap.add_argument("--positions", type=int, default=1000, help="per set, for the search evals")
    ap.add_argument("--eval-sets", nargs="*", default=["data/eval/pons.npz", "data/eval/random.npz", "data/eval/selfplay.npz", "data/eval/critical.npz"])
    ap.add_argument("--threads", type=int, default=max(1, len(os.sched_getaffinity(0)) - 1))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sets = load_sets(a.eval_sets)
    tmp = tempfile.mkdtemp()
    results = {}
    for f in a.models:
        path = f
        if not f.endswith(".onnx"):
            from alphafour.export import export_onnx, load_model_file

            model, _arch, _ck = load_model_file(f)
            path = os.path.join(tmp, f"{Path(f).parent.parent.name}_{Path(f).stem}.onnx")
            export_onnx(model, path, check=False)
        sess = session(path, min(16, a.threads))

        def evaluate(boards, sess=sess):
            out = []
            for s in range(0, len(boards), 4096):
                out.append(sess.run(None, {"planes": _engine.encode_planes(np.ascontiguousarray(boards[s : s + 4096]))})[0])
            return np.concatenate(out) if out else np.zeros((0, 11), np.float32)

        rec = {"onnx_bytes": os.path.getsize(path), "latency_ms_b1": latency_ms(path, 1), "latency_ms_b8": latency_ms(path, 8)}
        modes = {"raw": eval_raw(evaluate, sets)}
        for v in a.visits:
            modes[f"mcts{v}"] = eval_search(evaluate, sets, v, a.positions, threads=min(16, a.threads))
        for mode, per in modes.items():
            rec[mode] = {"weak": grouped(per, "weak_acc"), "strict": grouped(per, "strict_acc"), "per_set": {n: m["weak_acc"] for n, m in per.items()}}
        results[f] = rec
        line = " | ".join(f"{mode} " + " ".join(f"{g} {100 * rec[mode]['weak'][g]:.2f}" for g in GROUPS) for mode in modes)
        print(f"[{f}] latency {rec['latency_ms_b1']:.3f} ms (b1) {rec['latency_ms_b8']:.3f} ms/eval (b8) | {line}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
