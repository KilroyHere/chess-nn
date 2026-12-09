# recur20: more computation per move (recurrent depth, line refinement) and heads2 at 20M

- **Status:** planned (not launched)
- **Card written:** before launch. Design, prior work and requirements: docs/recurrence_plan.md.

## Question
1. Does the best-line gain (heads2: +3.4 puzzle points, +83 Elo at 2M) hold at 10× the data?
2. Does more computation per move help a 1M-parameter model: a shared core run twice (R1), a core run
   a variable number of times with more iterations at play time (R2), or several lines refined
   together and read by the move choice (R3)?

## Setup
First 20M positions of the Lichess evals with lines (`data/lichess_l` shards 000-009, same positions
as Phase 2's 20M runs), best config + `--pad-heads`, seeds 0 and 1, batch 1024, the standard schedule
for 20M. 24 GB GPUs, one box per seed, checkpoints every 2,000 steps. Per-puzzle results saved.
Phase 2's `p2_best20` (71.2%, older code path) is a sanity check for base20, not the control.

## Arms
| Arm | Flags (planned) | Params | Compute vs base | Question |
|---|---|---|---|---|
| base20 | best config | 973K | 1× | Control |
| heads2_20 | `--line-mode heads --line-len 2` | 986K (973K at play) | 1.05× | Does heads2 hold at 20M? |
| R1 | `--prelude 2 --core 4 --coda 2 --iters 2` | 973K | 1.5× | Does extra computation help? |
| R2 | as R1, `--iters-train 1-4 --bptt 2`; tested at 1, 2, 4, 8 | 973K | about 1.75× | Does thinking longer at play time help? |
| R3 | as R1, `--iters 3 --line-mode refine --line-len 3 --line-pvs 5` | about 990K | about 2.8× | Does refining lines, then deciding, beat heads2? |

## Decision rule
- **heads2_20:** adopt for the 180M run if it gains at least 0.7 points over base20 with both seeds
  positive (as at 2M), then confirm in games.
- **R1, R2 vs base20; R3 vs heads2_20** (R3 sees the same line targets, so heads2 is its fair
  control): promote to a game test if it gains at least 1.0 point with both seeds positive, or at
  least 2 points in the 1600+ bands with no overall loss.
- **R2's test-time scaling** counts as real if the 2000+ bands improve by at least 1 point from 2 to 8
  iterations in both seeds. A flat or falling curve means the model doesn't use the extra
  iterations.
- **Cost limits:** up to 4× play-time compute is acceptable (the browser engine stays fast at 1M
  parameters); a training slowdown is acceptable for this test, but a promoted arm's cost goes into
  the 180M decision.
- Gains under 0.5 points, or seeds that disagree, are noise.
- **Game test:** 600 games per model vs Stockfish 19 (1320, 1600, 1900, or 1600, 1900, 2200 if these
  models are near 2000). Confirmed at +35 Elo with both seeds above the control's mean.

## Result
(pending)

## Decision
(pending)
