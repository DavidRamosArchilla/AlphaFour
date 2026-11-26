"""GPU inference throughput of one model, measured in a window synchronised across processes.
Used by scripts/slurm/mps_test.sbatch to compare time-slicing and CUDA MPS when processes share a GPU.
usage: python scripts/gpu_share_bench.py MODEL BATCH START_EPOCH SECONDS"""
import sys, time, torch
from alphafour.models import build_model
from alphafour.inference import InferenceRunner, pinned
name, batch, t0, secs = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
torch.backends.cudnn.benchmark = True
r = InferenceRunner(build_model(name), "cuda", max_batch=batch, bucket=batch, compile=True)
hin, hout = pinned((batch, 2), torch.int64), pinned((batch, 11), torch.float32)
for _ in range(10):
    r.launch(hin, hout, batch).synchronize()
if time.time() > t0:
    print(f"{name}: LATE by {time.time()-t0:.0f}s", flush=True)
while time.time() < t0:
    r.launch(hin, hout, batch).synchronize()   # keep the GPU busy until the window opens
it, t = 0, time.time()
while time.time() - t < secs:
    r.launch(hin, hout, batch).synchronize(); it += 1
print(f"{name:14s} b{batch} {it*batch/(time.time()-t)/1e3:8.1f}k evals/s", flush=True)
