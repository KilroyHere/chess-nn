# Recurrent depth and line refinement: plan (20M positions)

Status: planned, not launched. Card: `experiments/cards/recur20.md`.

## Why

Every model so far picks a move in one pass of 8 layers. The 180M model (2132 Elo) still solves only
a minority of 2000+ puzzles: combinations deeper than 2-3 moves don't fit in that fixed amount of
computation. More data mostly adds knowledge, and gains are already flattening (2M → 20M: +16.5
puzzle points, 20M → 180M: +5.2). Two ways to give the model more *computation* without more
parameters:

1. **Recurrent depth.** Run a shared block of layers several times. Same parameters, more steps of
   thought, and the number of steps can grow at play time on hard positions.
2. **Line refinement (look ahead in latent space).** Hold a few candidate lines as extra tokens,
   refine all of them together for several rounds (any move in any line can change), and let the
   move choice read from them. The best-line test trained lines but never used them at play time
   (squares could not see the line tokens), and `ar` fixed each move once predicted.

## Prior work

| Work | Result | How it relates |
|---|---|---|
| [Schwarzschild et al., NeurIPS 2021](https://arxiv.org/abs/2106.04537) | Recurrent nets solve more chess puzzles than feed-forward ones; more iterations at test time help further (modestly on chess) | Arm R2's test-time iteration sweep |
| [DiffuSearch, ICLR 2025](https://arxiv.org/abs/2502.19805) | Models future moves and positions with discrete diffusion and refines them jointly instead of searching; reports about +540 Elo over its own one-step policy and better puzzle results than an MCTS policy | Arm R3 is a smaller, cheaper version of this idea (lines of moves, not future boards) |
| [Geiping et al., 2025](https://arxiv.org/abs/2502.05171) (recurrent depth) | Prelude / shared recurrent core / coda, random iteration count in training, truncated backprop; quality rises with test-time iterations | The model structure used here |

Their baselines differ from ours, so their gains are direction, not forecast.

## Design

**Structure (all recurrent arms):** prelude of 2 layers, core of 4 layers shared across iterations,
coda of 2 layers. With 1 iteration this is the current 8-layer model with the same parameters
(about 973K). Each iteration's core input is the previous core output plus the prelude output
(input injection, keeps long loops stable). No per-iteration parameters, so a trained model can run
more iterations than it was trained with.

**Line refinement (R3):** 5 lines × 3 moves = 15 line tokens after the 64 squares (padded to 80).
They start as learned blanks plus a (line, step) embedding. After each core iteration a line head
predicts every token's move (from/to scores over the squares, like the policy head); the next
iteration's token is the (line, step) embedding plus the expected embedding of that predicted move,
so refinement is differentiable. Full attention between squares and lines both ways. Targets:
Stockfish's top 5 lines, first 3 moves each (already in the line data), loss at every iteration
(deep supervision), missing moves masked. The move is still chosen by the policy head on the
squares, which now see the lines. At play time the lines start blank: no Stockfish input.

## Arms (20M positions, 2 seeds)

| Arm | What changes | Compute per position (vs base) | Question |
|---|---|---|---|
| base20 | best config | 1× | Control (expected near Phase 2's 71.2%) |
| heads2_20 | `--line-mode heads --line-len 2` | 1.05× | Does the 2M gain (+3.4 pts, +83 Elo) hold at 10× data? |
| R1 | core run 2× (fixed) | 1.5× | Does extra computation help at all? |
| R2 | core run 1-4× at random in training; tested at 1, 2, 4, 8 | about 1.75× training | Does thinking longer at play time help, most on 2000+ puzzles? |
| R3 | line refinement, core run 3× | about 2.8× | Does imagining lines, then deciding, beat training-only line targets (heads2)? |

## What it takes

1. **Data:** line data for the first 20M positions (10 shards, about 10 GB), prepared once on a
   small CPU box (about 1 hour) and stored in S3. It is reused by every later 20M batch. Check that
   the positions match Phase 2's `data/lichess` shards 000-009 (as they did at 2M).
2. **Code:** recurrent structure and iteration flags in `pt/model.py`; line refinement mode; training
   with random iterations, truncated backprop and deep supervision in `pt/train.py`; puzzle scores at
   several iteration counts logged for the registry; `--iters` in `pt/engine.py` and `pt/play.py`.
3. **Tests before launch:** 1-iteration model equals the plain model's output; 200-step CPU smoke run
   of every arm; GPU memory check of R3 at batch 1024 on a 24 GB GPU (gradient accumulation if it
   doesn't fit, so the batch stays the same).
4. **Compute:** about 4 GPU-hours per seed on an L4 (base 28 min, heads2 30, R1 45, R2 55, R3 80), so
   about 8 GPU-hours. Two boxes, one per seed, about 4.5 hours wall time. 24 GB GPUs only (no T4).
   Checkpoints every 2,000 steps so a spot reclaim resumes instead of restarting.
5. **Games:** every arm that passes the puzzle rule plays 600 games (CPU box, about 1 hour).
6. **Cost at today's spot prices** (L4 box about $0.80/h, 32-core CPU box about $0.60/h): about $7-9 in
   total, about $4-5 with 1 seed.
