"""Throughput / latency benchmarks used to size runs and to compare architectures.

  python -m alphafour.bench gpu   [--models resnet_s transformer_s ...] [--batch 1024]
  python -m alphafour.bench cpu   [--models ...]            # ONNX Runtime 1-thread + numpy latency (deployment)
  python -m alphafour.bench engine [--threads 8] [--games 1024]
  python -m alphafour.bench --quick                          # small sanity run of all three
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time

import numpy as np
import torch

from . import _engine
from .models import build_model, count_flops, count_params


def bench_gpu(models, batch=1024, seconds=3.0, compile=True) -> list[dict]:
    from .inference import InferenceRunner, pinned

    out = []
    torch.backends.cudnn.benchmark = True
    for name in models:
        m = build_model(name)
        r = InferenceRunner(m, "cuda", max_batch=batch, bucket=batch, compile=compile)
        hin = pinned((batch, 2), torch.int64)
        hout = pinned((batch, 11), torch.float32)
        for _ in range(5):
            r.launch(hin, hout, batch).synchronize()
        t, it = time.time(), 0
        while time.time() - t < seconds:
            r.launch(hin, hout, batch).synchronize()
            it += 1
        dt = time.time() - t
        rec = {"model": name, "params": count_params(m), "mflops": count_flops(m) / 1e6, "batch": batch, "evals_per_s": it * batch / dt}
        print(f"[gpu] {name:16s} {rec['params']/1e6:6.2f}M {rec['mflops']:7.1f} MFLOPs  {rec['evals_per_s']/1e3:8.1f}k evals/s", flush=True)
        out.append(rec)
    return out


def bench_cpu(models, seconds=2.0) -> list[dict]:
    """Deployment latency: ONNX Runtime with 1 thread (≈ browser WASM) and numpy (≈ Kaggle)."""
    import onnxruntime as ort

    from .deploy.numpy_model import NumpyNet
    from .export import export_numpy, export_onnx, random_planes
    from .models import resolve

    out = []
    tmp = tempfile.mkdtemp()
    for name in models:
        m = build_model(name).eval()
        p_onnx, p_npz = os.path.join(tmp, f"{name}.onnx"), os.path.join(tmp, f"{name}.npz")
        export_onnx(m, p_onnx, check=False)
        export_numpy(m, resolve(name), p_npz)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(p_onnx, so, providers=["CPUExecutionProvider"])
        net = NumpyNet.load(p_npz)
        rec = {"model": name}
        for b in (1, 16):
            x = random_planes(b)
            for label, fn in (("onnx", lambda: sess.run(None, {"planes": x})), ("numpy", lambda: net(x))):
                fn()
                t, it = time.time(), 0
                while time.time() - t < seconds:
                    fn()
                    it += 1
                rec[f"{label}_ms_per_eval_b{b}"] = 1000 * (time.time() - t) / it / b
        print(f"[cpu] {name:16s} onnx-1thr {rec['onnx_ms_per_eval_b1']:.2f} ms (b1) {rec['onnx_ms_per_eval_b16']:.2f} ms/eval (b16) | numpy {rec['numpy_ms_per_eval_b1']:.2f} / {rec['numpy_ms_per_eval_b16']:.2f}", flush=True)
        out.append(rec)
    return out


def bench_engine(threads=8, games=1024, seconds=5.0) -> dict:
    eng = _engine.SelfPlayEngine({}, games_per_group=games, n_groups=2, n_threads=threads, seed=1)
    bufs = [np.zeros((games, 2), np.int64) for _ in range(2)]
    res = [None, None]
    t = time.time()
    ev = 0
    while time.time() - t < seconds:
        for g in range(2):
            n = eng.step(g, res[g], 0, bufs[g])
            res[g] = _engine.fake_eval(bufs[g][:n])
            ev += n
    dt = time.time() - t
    st = eng.stats(False)
    rec = {"threads": threads, "games": 2 * games, "requests_per_s": ev / dt, "sims_per_s": st["sims"] / dt}
    print(f"[engine] threads {threads}: {rec['requests_per_s']/1e3:.0f}k requests/s, {rec['sims_per_s']/1e3:.0f}k sims/s (fake evaluator, CPU only)", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?", default="all", choices=["all", "gpu", "cpu", "engine"])
    ap.add_argument("--models", nargs="*", default=["resnet_s", "transformer_s", "hybrid_s", "resnet_m", "transformer_m"])
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--games", type=int, default=1024)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    threads = a.threads or max(1, len(os.sched_getaffinity(0)) - 2)
    res = {}
    if a.quick:
        a.models = ["resnet_s", "transformer_s"]
    if a.what in ("all", "engine"):
        res["engine"] = bench_engine(threads, a.games, 2.0 if a.quick else 5.0)
    if a.what in ("all", "gpu") and torch.cuda.is_available():
        res["gpu"] = bench_gpu(a.models, a.batch, 1.0 if a.quick else 3.0)
    if a.what in ("all", "cpu"):
        res["cpu"] = bench_cpu(a.models, 0.5 if a.quick else 2.0)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
