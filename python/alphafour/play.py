"""Play against a trained model in the terminal.

  python -m alphafour.play --model runs/local_resnet_s/models/model_000300.pt [--visits 800] [--second]
  python -m alphafour.play --latest runs/local_resnet_s            # newest published model of a run
  python -m alphafour.play --solver                                  # play the perfect solver instead
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import _engine
from .rundir import RunDir


def ai_move(searcher, runner, visits: int, leaves: int = 16):
    searcher.begin(visits)
    buf = np.zeros((leaves, 2), np.int64)
    while not searcher.done():
        n = searcher.gather(leaves, buf)
        if n:
            searcher.apply(runner.evaluate(buf[:n]))
    info = searcher.info()
    return searcher.best_move(0.0), info


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--model")
    g.add_argument("--latest")
    g.add_argument("--solver", action="store_true")
    ap.add_argument("--visits", type=int, default=800)
    ap.add_argument("--second", action="store_true", help="you play second")
    a = ap.parse_args()
    runner = searcher = solver = None
    if a.solver:
        solver = _engine.Solver(tt_log2=24)
    else:
        from .export import load_model_file
        from .inference import InferenceRunner

        path = a.model or RunDir(a.latest).model_path(RunDir(a.latest).latest_version())
        model, arch, ck = load_model_file(path)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        runner = InferenceRunner(model, dev, max_batch=64, bucket=16, use_graphs=dev == "cuda", amp=False)
        searcher = _engine.Searcher({"full_visits": a.visits}, seed=0)
        print(f"model {Path(path).name}: {arch}")
    board = _engine.Board()
    if searcher:
        searcher.set_board(board)
    human_first = not a.second
    while not board.is_terminal():
        print("\n" + str(board))
        human_turn = (board.ply % 2 == 0) == human_first
        if human_turn:
            s = input("your move (1-7, q to quit): ").strip()
            if s == "q":
                return
            if not s.isdigit() or not board.can_play(int(s) - 1):
                print("illegal")
                continue
            col = int(s) - 1
        elif solver:
            scores = solver.analyze(board)
            col = max((c for c in range(7) if scores[c] is not None), key=lambda c: (scores[c], -abs(c - 3)))
            print(f"solver scores: {scores} → plays {col + 1}")
        else:
            col, info = ai_move(searcher, runner, a.visits)
            w, d, l = info["wdl"]
            print(f"AI plays {col + 1}   (win {w:.0%} draw {d:.0%} loss {l:.0%}; visits {info['visits']})")
        board.play(col)
        if searcher:
            searcher.play(col)
    print("\n" + str(board))
    o = board.outcome()
    print({0: "draw"}.get(o, "first player wins" if o == 1 else "second player wins"))


if __name__ == "__main__":
    main()
