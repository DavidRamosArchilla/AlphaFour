# Cluster phase 3 (2026-12-03 → 12-05): long pure-self-play runs (E1-pure, E6)

Two GPUs. Slot C (job 5857): the 58 h E5 control branched into pure self-play for 24 h, and a pure
ResNet-S from scratch with seed 1 (48 h). Slot D (job 5858): the S-tier architecture comparison
redone with pure self-play (48 h, seed 0, three families on one GPU). "Pure" = no tactics,
MCTS-solver bounds or adjudication while generating data. Evaluation and deployment still search
with them. Groups and metrics as in `e1.md`: weak accuracy, means of the last 6 evals; core = Pons
L1–L3 + random; critical = only-move positions. Tables/plots: `e1p/`, `e6/`; deployment
comparison `tournament_pure/`.

## E1-pure: the S-tier architecture comparison with pure self-play (48 h)
| run | games | raw core | raw selfplay | raw critical | 64 v. critical | 256 v. critical |
|---|---|---|---|---|---|---|
| ResNet-S, enhanced (E1) | 52.0M | 84.71 | 93.50 | 74.49 | 98.87 | 99.41 |
| Hybrid-S, enhanced (E1) | 43.0M | 84.77 | 93.76 | 74.73 | 98.64 | 99.34 |
| Transformer-S, enhanced (E1) | 34.4M | 82.41 | 92.84 | 70.26 | 98.63 | 99.00 |
| ResNet-S, pure | 77.6M | 97.11 | 97.49 | 95.82 | 98.72 | 99.20 |
| **Hybrid-S, pure** | 72.2M | **97.60** | **98.25** | **96.73** | **99.14** | **99.52** |
| Transformer-S, pure | 55.9M | 97.10 | 98.01 | 95.92 | 98.96 | 99.48 |

- The E2 result holds for every family over 48 h: +12 to +15 pp raw core, +21 to +26 pp raw critical.
- The architecture gap mostly closes. Under the enhanced recipe the Transformer was 2.3 pp behind
  on raw core; under pure self-play all three are within 0.5 pp. Hybrid is best on every column, by
  small margins. The Transformer still generates fewer games (its inference is about 2× slower).
- Pure self-play also plateaus, at about 97% raw core after about 5 h (`e1p/weak_acc_vs_hours.png`).

## E6: a second pure seed, and the shipped model branched into pure self-play
| run | games | raw core | raw selfplay | raw critical | 64 v. critical | 256 v. critical |
|---|---|---|---|---|---|---|
| E5 control (shipped; 58 h enhanced) | 69.1M | 84.62 | 93.61 | 74.90 | 99.08 | 99.56 |
| E5 control + 24 h pure | 69.1M + 89.4M | 97.15 | 97.80 | 95.98 | 98.95 | 99.56 |
| ResNet-S pure, seed 0 (E1-pure) | 77.6M | 97.11 | 97.49 | 95.82 | 98.72 | 99.20 |
| ResNet-S pure, seed 1 | 186.5M | 97.32 | 97.88 | 96.26 | 99.06 | 99.50 |

- Branching is almost instantaneous: the 58 h model's raw core goes from 84.6 to 96.7 after 30 min
  (1.9M pure games) and 97.4 after 1 h, then stays flat for the remaining 23 h. The old policy was
  distorted by the enhanced recipe's training targets, not limited by capacity or experience.
- Seed 1 generated 2.4× more games than seed 0 in the same 48 h: slot C's GPU ran two runs, slot
  D's ran three. It ends only 0.2 pp higher, which confirms the plateau.

## Deployment budget (CPU, ONNX Runtime 1 thread; `tournament_pure/`)
3000 critical positions per budget, plus games against the perfect solver from all 49 two-ply
openings, with both colours. The node was quieter than on 12-03, so every model gets about 2.5× more
visits than in `tournament_final/`. Compare rows within this table only.

| model | critical @100 ms | @300 ms | @1 s | vs solver @100 ms | 64 v. critical | 256 v. critical | raw core | ms/eval (b1) |
|---|---|---|---|---|---|---|---|---|
| **shipped (E5 control)** | 99.55 | 99.69 | 99.72 | **98/98** | **99.22** | **99.57** | 84.57 | 0.27 |
| E6 pure seed 1 | 99.52 | **99.79** | 99.79 | **98/98** | 98.89 | 99.38 | 97.43 | 0.28 |
| E6 pure branch of E5 | 99.55 | 99.72 | **99.86** | 97/98 | 99.02 | 99.49 | 97.12 | 0.29 |
| E1-pure ResNet-S | 99.38 | 99.65 | 99.76 | 96/98 | 98.90 | 99.27 | 97.24 | 0.29 |
| E1-pure Hybrid-S | **99.62** | **99.79** | 99.83 | 97/98 | 99.20 | 99.56 | **97.71** | 0.34 |
| E1-pure Transformer-S | 99.34 | 99.62 | 99.76 | 97/98 | 99.04 | **99.57** | 97.60 | 0.61 |

**With search, no pure model beats the shipped one.** On critical positions no model differs
from it by more than 0.21 pp (6 of 3000 positions) at any time budget, which is noise level (one
standard error is about 0.13 pp per measurement). At a fixed 64 or 256 visits the shipped model is
as good or better. Only it and seed 1 keep the theoretical result in all 98 games against the
solver: the E1-pure models throw away one or two wins as draws, and the branch turns one draw into
a loss. The deployed search, with tactics and solver bounds, already recovers what the better raw
policy knows. The web game (0.3–3 s per move) and the Kaggle agent (1.2 s) play at budgets where
all of these tie.

## What this means
1. **The shipped model stays.** The 13 pp raw-policy gain does not turn into playing strength at the
   budgets we deploy at, and even at 64 visits the shipped model is as good or better on critical positions. A
   pure model would only be the better choice for play without search (raw core 97 vs 85%); Hybrid-S
   or seed 1 would be the candidates.
2. Recipe: use pure self-play from the start. It matches the shipped model's time-budget results
   (critical positions at 100 ms–1 s, 98/98 against the solver) after 48 h from scratch (seed 1),
   with a much better raw policy. With pure self-play, the choice of architecture matters little at
   the S tier.
3. Both recipes plateau after about 5–8 h on one shared H200. Longer runs, more games, a second seed
   or branching from a long run do not move the deployed strength. Measuring further gains needs
   harder evaluation, such as more positions, lower budgets or head-to-head matches, rather than more
   self-play.
