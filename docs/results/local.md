# Local phase (RTX 4060, 2026-11-25/26)

Hardware: i5-12600KF (16 threads, WSL2), RTX 4060 8 GB, torch 2.7 cu126. GPU time used ≈ 3.2 h
(2 × 70-min RL runs, probe, smoke tests, benchmarks).

## Engine checks
- Bitboard vs naive 6×7 implementation over 20k random games; position counts = OEIS A212693 (ply 0–8).
- Solver: **all 6,000 Pons benchmark positions exact**. Mean time per position (1 thread):
  End-Easy 0.04 ms, Middle-Easy 0.11 ms, Middle-Medium 2.8 ms, Begin-Easy 0.28 ms, Begin-Medium 81 ms;
  Begin-Hard 0.72 s wall on 12 threads (Pons C++: 4.6 µs / 37 µs / 3.2 ms / 255 µs / 97 ms / 5.5 s).
- MCTS with the solver as an oracle evaluator plays value-preserving moves in 120/120 test positions
  (pure and enhanced search); self-play output is bit-identical with 1 and 8 threads.

## Throughput (RTX 4060)
| network | params | MFLOPs/eval | GPU evals/s (batch 1024, compiled) | numpy ms/eval (Kaggle) |
|---|---|---|---|---|
| resnet_s | 0.49M | 37.5 | 521k | 1.8 |
| transformer_s | 0.49M | 41.4 | 141k | 3.2 |
| hybrid_s | 0.39M | 31.5 | 334k | 2.0 |
| resnet_m / transformer_m | 3.1M | 249 / 262 | 67k / 20k (eager) | – |

The Rust engine alone supplies 1.3–1.9M network requests/s (4–12 threads), so local self-play is GPU-bound.

## RL runs (70 min each, identical settings; only the network and weight decay differ)
`configs/runs/local_{resnet,transformer}_s.yaml` — 2×1024 concurrent games, 600/100 visits (p_full 0.25),
batch 1024, reuse 4, AdamW.

| run | games | train steps | games/s | raw weak acc* | +64 sims* |
|---|---|---|---|---|---|
| ResNet-S | 3.00M | 65k | 795 | 83.4% | 98.6% |
| Transformer-S | 0.62M | 14k | 189 | 74.7% | 97.0% |

\* averaged over Pons' 5 cheaper sets + 3,000 random-play positions (non-trivial positions only).
Learning curves: `docs/results/local/weak_acc_vs_hours.png`, `web/blog/img/curves.png`.

Final ResNet-S on positions from its own self-play games (ply ≥ 12, n = 1,146 non-trivial):
raw 93.2% weak / 83.9% strict (value head 97.3%); 64 sims 98.3% / 88.3%; 256 sims **99.35%** / 89.6%.

## Controlled probe (same frozen data from both runs, 8,000 steps, batch 1024)
| model | params | MFLOPs | val policy CE | val value CE | raw weak, self-play pos. | raw weak, critical self-play | raw weak, random pos. |
|---|---|---|---|---|---|---|---|
| resnet_s | 0.49M | 37 | 0.9454 | 0.4503 | 92.8 / 92.0% | 83.5 / 84.7% | 76.7% |
| transformer_s | 0.49M | 41 | 0.9606 | 0.4551 | 88.9 / 89.0% | 75.4 / 78.8% | 66.6% |
| hybrid_s | 0.39M | 31 | 0.9478 | 0.4515 | 92.1 / 92.1% | 83.0 / 84.5% | 77.2% |

(self-play columns: positions from the ResNet run's games / from the Transformer run's games.)

## Deployment budget (CPU, ONNX Runtime 1 thread; `docs/results/tournament_local.json`)
Accuracy on 277 non-trivial self-play positions (one error ≈ 0.36 points):

| model | 100 ms | 300 ms | 1000 ms |
|---|---|---|---|
| ResNet-S (RL final) | 100.0% weak / 91.9% strict | 99.6% / 92.9% | 99.6% / 93.1% |
| Transformer-S (RL final) | 96.0% / 84.8% | 97.1% / 86.5% | 98.9% / 88.7% |

Head-to-head at 100 ms/move from all 49 two-move openings, both colours: **ResNet 61 – 14 Transformer, 23 draws**.

## Conclusions and what the cluster should test
1. At this scale the ResNet wins on every axis: GPU speed (≈4×), CPU speed (≈1.8×), and generalisation to
   off-distribution positions at equal data. The pure Transformer fits its training distribution almost as
   well but generalises worse — the opposite of the chess (Lc0) result, plausibly because the S tier is
   small and the data budget short.
2. The hybrid matches the ResNet with 20% fewer FLOPs → include it in E1 (it is) and watch it at the M tier.
3. Shipped model: ResNet-S (v333) → `web/models/alphafour.onnx`, `dist/kaggle_alphafour.py`, `dist/kaggle_perfect.py`.
4. Open questions for the cluster: does the Transformer close the gap at M/L size and longer runs (E1, probe_e1_m)?
   How much do tactics/MCTS-Solver, PCR, z/q mixing, dedup, random prefixes each contribute (E2)? How small can
   a distilled student be at the browser budget (E3 + distill)?
