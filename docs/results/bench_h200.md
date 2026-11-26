# Benchmarks on the cluster node (n001: 4× H200 NVL 141 GB, 2× Xeon 6972P = 192 cores)

torch 2.11.0+cu128, driver 590.48 (CUDA 13.1), H200 NVL power limit 600 W. Raw JSON: `bench_h200/`.
Produced by `scripts/slurm/setup_bench.sbatch` (2026-11-26).

## GPU inference (compiled + CUDA graphs, one process alone on the GPU), evals/s
| network | params | MFLOPs/eval | batch 1024 | batch 2048 | batch 4096 | RTX 4060, b1024 (local) |
|---|---|---|---|---|---|---|
| resnet_xs | 0.19M | 14.2 | 3.25M | 4.50M | 5.52M | – |
| resnet_s | 0.49M | 37.5 | 2.33M | 2.94M | 3.61M | 521k |
| transformer_s | 0.49M | 41.4 | 624k | 704k | 722k | 141k |
| hybrid_s | 0.39M | 31.5 | 1.31M | 1.58M | 1.75M | 334k |
| resnet_m | 3.11M | 248.5 | 847k | 1.12M | 1.21M | 67k (eager) |
| transformer_m | 3.06M | 261.5 | 220k | 239k | 252k | 20k (eager) |
| hybrid_m | 2.95M | 246.4 | 407k | 455k | 482k | – |
| resnet_l | 10.42M | 837.7 | 344k | 414k | 440k | – |
| transformer_l | 10.02M | 853.3 | 129k | 136k | 140k | – |

## Self-play engine (CPU only, fake evaluator, 2 × 2048 games)
| threads | requests/s | sims/s |
|---|---|---|
| 8 | 1.17M | 2.52M |
| 16 | 1.04M | 2.30M |
| 32 | 0.76M | 1.87M |
| 62 | 0.52M | 1.51M |

One engine stops scaling at about 8 threads: each step has sequential parts (cache inserts and
request dedup over all slots of the group), and on this 2-socket node more rayon threads only add
synchronisation. **So one run saturates at about 1M network requests/s whatever its CPU count.**
ResNet-S self-play therefore uses well under half of an H200. The way to use the node is to run
several runs per GPU (`scripts/slurm/pack.sbatch`) with about 8 engine threads each, not to give
one run many cores.

## Deployment latency (CPU, ONNX Runtime 1 thread / numpy), ms per eval
| network | ONNX b1 | ONNX b16 | numpy b1 | numpy b16 |
|---|---|---|---|---|
| resnet_xs | 0.09 | 0.07 | 0.56 | 0.36 |
| resnet_s | 0.21 | 0.17 | 1.21 | 0.78 |
| transformer_s | 0.55 | 0.40 | 2.37 | 2.06 |
| hybrid_s | 0.29 | 0.21 | 1.54 | 1.09 |

## Sharing one GPU between processes: time-slicing vs CUDA MPS
`scripts/slurm/mps_test.sbatch` (+ `scripts/gpu_share_bench.py`): concurrent inference processes
(batch 1024) measured over the same 15 s window. Fraction = evals/s ÷ the same model alone.

| processes | time-sliced (default) | MPS |
|---|---|---|
| resnet_s + transformer_s + hybrid_s | 322k / 322k / 322k evals/s → **0.87** of one GPU | 608k / 349k / 474k → **1.14** |
| 3 × resnet_s + resnet_l | 307k ×3 / 153k → **0.81** | 444k ×3 / 192k → **1.09** |
| resnet_m + transformer_m + hybrid_m + resnet_l | 170k / 57k / 85k / 85k → **0.89** | 156k / 87k / 104k / 108k → **1.12** |

Time-slicing hands out one batch per process per slice, so every process gets the same
batches/s whatever its model: light models collapse (resnet_s at 13% of its solo speed) and the
GPU is under-used. MPS runs the kernels concurrently: ~25–35% more aggregate throughput and a
split closer to equal compute. **Packed slots run with `AF_MPS=1`.** Packing fills idle gaps
(CPU-bound engines, Python overhead) but does not create GPU capacity: a saturated H200 delivers
≈1.1 "solo-equivalents" in total.
