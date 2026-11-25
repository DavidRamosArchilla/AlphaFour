"""Build single-file Kaggle ConnectX submissions.

  python -m alphafour.deploy.build_kaggle az --model runs/X/models/model_000123.pt --out dist/kaggle_alphafour.py
  python -m alphafour.deploy.build_kaggle test dist/kaggle_alphafour.py --games 10
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import io
import json
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def build_az(model_path: str, out: str, move_seconds: float = 1.2, c_init: float = 2.0, fp16: bool = True) -> Path:
    from ..export import load_model_file, numpy_weights

    model, arch, ck = load_model_file(model_path)
    W = numpy_weights(model)
    buf = io.BytesIO()
    np.savez(buf, **{k: v.astype(np.float16 if fp16 else np.float32) for k, v in W.items()})
    blob = base64.b64encode(zlib.compress(buf.getvalue(), 9)).decode()
    numpy_src = (HERE / "numpy_model.py").read_text()
    numpy_src = numpy_src.split('"""', 2)[2]  # drop module docstring
    tpl = (HERE / "kaggle_az_template.py").read_text()
    src = (
        tpl.replace("# __NUMPY_MODEL__", numpy_src)
        .replace("__ARCH_JSON__", json.dumps(arch))
        .replace("__WEIGHTS_B64__", blob)
        .replace("__SETTINGS_JSON__", json.dumps({"move_seconds": move_seconds, "c_init": c_init, "model_version": ck.get("version")}))
    )
    outp = Path(out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(src)
    return outp


def build_solver_binary() -> bytes:
    """Static (musl) af-kaggle binary, stripped."""
    import os
    import subprocess

    root = HERE.parents[2]
    env = dict(os.environ, CARGO_PROFILE_RELEASE_STRIP="symbols", CARGO_PROFILE_RELEASE_DEBUG="0")
    subprocess.run(["cargo", "build", "--release", "--target", "x86_64-unknown-linux-musl", "-p", "alphafour-cli", "--bin", "af-kaggle"], cwd=root / "rust", env=env, check=True)
    return (root / "rust/target/x86_64-unknown-linux-musl/release/af-kaggle").read_bytes()


def build_perfect(model_path: str, out: str, book_path: str | None = None, move_seconds: float = 1.0) -> Path:
    """AlphaZero agent + book + native solver (exact play whenever the solver finishes in time)."""
    az = build_az(model_path, out, move_seconds)
    binary = build_solver_binary()
    book = Path(book_path).read_bytes() if book_path else b""
    wrapper = (HERE / "kaggle_perfect_wrapper.py").read_text()
    wrapper = wrapper.replace("__BIN_B64__", base64.b64encode(zlib.compress(binary, 9)).decode())
    wrapper = wrapper.replace("__BOOK_B64__", base64.b64encode(zlib.compress(book, 9)).decode() if book else "")
    az.write_text(az.read_text() + "\n\n" + wrapper)
    return az


def load_agent(path: str):
    spec = importlib.util.spec_from_file_location("kaggle_agent", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_agent(path: str, games: int = 6, opponents=("negamax", "random")):
    from kaggle_environments import make

    mod = load_agent(path)
    times = []

    def timed(obs, cfg):
        t = time.time()
        a = mod.agent(obs, cfg)
        times.append(time.time() - t)
        return a

    for opp in opponents:
        res = {"win": 0, "draw": 0, "loss": 0}
        for g in range(games):
            env = make("connectx", debug=False)
            agents = [timed, opp] if g % 2 == 0 else [opp, timed]
            env.run(agents)
            me = 0 if g % 2 == 0 else 1
            r = env.state[me].reward
            res["win" if r == 1 else "draw" if r == 0 else "loss"] += 1
            if env.state[me].status not in ("DONE",):
                print("status:", env.state[me].status)
        print(f"vs {opp}: {res}")
    print(f"move time: mean {np.mean(times):.2f}s max {np.max(times):.2f}s over {len(times)} moves")
    print(f"file size: {Path(path).stat().st_size / 1e6:.2f} MB")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("az")
    a1.add_argument("--model", required=True)
    a1.add_argument("--out", default="dist/kaggle_alphafour.py")
    a1.add_argument("--move-seconds", type=float, default=1.2)
    a1.add_argument("--c-init", type=float, default=2.0)
    a1.add_argument("--fp32", action="store_true")
    a3 = sub.add_parser("perfect")
    a3.add_argument("--model", required=True)
    a3.add_argument("--book", default=None)
    a3.add_argument("--out", default="dist/kaggle_perfect.py")
    a2 = sub.add_parser("test")
    a2.add_argument("path")
    a2.add_argument("--games", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "az":
        p = build_az(a.model, a.out, a.move_seconds, a.c_init, fp16=not a.fp32)
        print(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")
    elif a.cmd == "perfect":
        p = build_perfect(a.model, a.out, a.book)
        print(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")
    else:
        test_agent(a.path, a.games)


if __name__ == "__main__":
    main()
