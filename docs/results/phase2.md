# Cluster phase 2 (2026-11-30 → 12-02): plateau test (E5), ablations (E2), teacher + distillation

Two GPUs (slot A: E5 then E2, ten 12 h runs at once; slot B: teacher, distillation). Seed 0.
Groups and metrics as in `e1.md` (weak accuracy; core = Pons L1–L3 + random; critical = only-move
positions). Tables/plots: `e5/`, `e2/`, `e3/`; `distill_e3.*`, `probe_e1_m.*`; deployment
comparisons `tournament_final/`.

## E5: why does E1 plateau after ~8 h? Ten-hour branches of the 48 h ResNet-S
| branch | games | raw core | raw critical | 64 v. critical | 256 v. critical |
|---|---|---|---|---|---|
| branch point (48 h) | 52.0M | 84.71 | 74.49 | 98.87 | 99.41 |
| control (const LR 1e-3) | +17.1M | 84.65 | 74.96 | 99.09 | 99.58 |
| LR annealed 1e-3 → 1e-4 | +18.3M | 85.13 | 75.63 | 98.91 | 99.33 |
| 20M-entry replay window | +17.5M | 85.07 | 75.14 | 99.06 | 99.52 |
| 1600/200 visits | +10.2M | 84.90 | 74.69 | 98.89 | 99.46 |
| all three | +10.9M | 84.74 | 74.77 | 98.67 | 99.12 |

**Nothing lifts the plateau** (raw noise ±0.2–0.5 pp, search ±0.1 pp). It is not the LR schedule,
the replay window, or the strength of the search targets.

## E2: ablations, 12 h, ten runs sharing one GPU (baselines in the same phase)
| run | games | raw core | raw selfplay | raw critical | 64 v. critical | 256 v. critical |
|---|---|---|---|---|---|---|
| base (ResNet-S) | 10.7M | 83.59 | 93.21 | 72.72 | 98.53 | 99.43 |
| **pure** (no tactics, solver bounds, adjudication) | 7.7M | **96.79** | **97.18** | **95.30** | **99.01** | **99.55** |
| no PCR (225 visits every move) | 4.1M | 85.03 | 93.09 | 74.61 | 98.50 | 99.30 |
| z only (value target = game result) | 11.2M | 85.86 | 93.44 | 76.75 | 98.58 | 99.26 |
| q only (value target = search value) | 10.4M | 84.67 | 92.98 | 73.56 | 98.69 | 99.48 |
| no dedup | 10.0M | 83.29 | 92.55 | 72.75 | 97.32 | 98.13 |
| no random opening prefixes | 17.1M | 76.85 | 90.80 | 66.32 | 95.43 | 97.13 |
| base (Transformer-S) | 5.7M | 81.04 | 91.44 | 69.00 | 98.51 | 99.28 |
| Transformer-S + smolgen | 4.0M | 80.95 | 93.72 | 69.99 | 98.62 | 99.01 |
| Transformer-S, absolute positions only | 6.0M | 64.25 | 77.33 | 45.43 | 91.17 | 92.74 |

- **The search enhancements cause the plateau.** Self-play without tactics, MCTS-solver bounds
  and adjudication gives a raw policy that is +13 pp better on core and +23 pp better on critical
  positions, in 12 h with fewer games. Value-head accuracy goes from 84.4% to 88.4%. With search
  it is as good or better. When the search solves tactics and decided games end early, the
  network never has to learn tactics, and those positions barely appear in its training targets.
- Random opening prefixes are essential (without them −7 pp raw, −2.3 pp with 256 visits):
  diversity is what generalises.
- Dedup matters with search (−1.2 pp at 64 visits, −1.3 pp at 256 without it).
- PCR, z/q mixing: no clear effect at 12 h (z-only is a bit better raw, not with search).
- The Transformer needs relative position biases (absolute-only collapses); smolgen adds nothing
  at this size, at 7× the parameters.

## Teacher (ResNet-L, 60 h of trainer time) and distillation
The teacher plateaued at the same raw level (core 82–83%, 256 v. critical 99.4–99.7%) despite a
20× larger network, which confirms the ceiling comes from the recipe, not capacity. Students
distilled from 20M of its samples (60k steps) are worse than the S models trained by RL directly:
| student | raw core | raw critical | 256 v. critical | critical @100 ms CPU | vs solver |
|---|---|---|---|---|---|
| ResNet-S | 80.39 | 68.94 | 97.24 | 97.31 | 93/98 |
| ResNet-XS | 79.49 | 68.51 | 96.00 | 96.62 | 90/98 |
| Hybrid-S / Transformer-S (raw core) | 81.27 / 74.12 | | | | |
The planned RL fine-tunes of the students failed at start-up (`train.lr=5e-4` was read as a string,
since fixed in `parse_overrides`). Given the students, rerunning them is not worth it.

## M-tier probe (same frozen E1-M data)
ResNet-M 83.44 ≈ Hybrid-M 83.38 > Transformer-M 78.76 raw core (critical 73.07 / 72.79 / 67.34): the
same ranking as at S. The Transformer gap halves at M (S: −8 / −10 pp) but does not close.

## Deployment budget (CPU, ONNX Runtime 1 thread; `tournament_final/`)
| model | critical @100 ms | @300 ms | @1 s | vs solver @100 ms | raw core |
|---|---|---|---|---|---|
| shipped (local, RTX 4060) | 99.03 | 99.31 | 99.79 | 94/98 | 83.34 |
| E1 ResNet-S (48 h) | 99.45 | 99.62 | 99.69 | 98/98 | 84.82 |
| E5 control (58 h) | 99.55 | 99.59 | 99.76 | **98/98** | 84.57 |
| E5 annealed (58 h) | 99.45 | 99.59 | 99.72 | 98/98 | 84.79 |
| E2 base (12 h) | 99.41 | 99.65 | 99.76 | 94/98 | 83.94 |
| **E2 pure (12 h)** | **99.59** | **99.65** | **99.79** | 94/98 | **96.68** |
| E2 z only (12 h) | 99.34 | 99.59 | 99.76 | 97/98 | 85.89 |
| teacher (ResNet-L) | 97.82 | 98.76 | 99.59 | 96/98 | 82.61 |
| distilled ResNet-S / XS | 97.31 / 96.62 | 98.20 / 97.58 | 98.65 / 98.07 | 93 / 90 | 80.4 / 79.5 |

The pure model is best on critical positions at every budget, but after only 12 h it loses 4
theoretical results against the solver from the 49 openings, like the 12 h base run. The long
runs (48–58 h) are perfect there, so opening play needs the longer runs' experience.

## What this means
1. Recipe change: drop tactics/solver bounds/adjudication from **self-play**. Keep them in the
   deployed search (all evals above use it), where they help.
2. Next: a long pure run (24–48 h; or branch the 58 h E5 control into pure self-play) should
   combine pure's tactics with the long runs' opening play. Redo E1 at the S tier with pure
   self-play: the architecture gaps were all measured under the enhanced recipe.
3. Ship now: E5 control (58 h) is a safe upgrade over the shipped model (98/98 vs 94/98 against the
   solver, 99.55 vs 99.03 on critical positions at 100 ms). Replace it if a long pure run beats it.
4. Drop distillation from this teacher; drop smolgen.
