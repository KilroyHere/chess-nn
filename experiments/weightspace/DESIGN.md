# Weight-space programming: design and rules

*Written 2026-12-27, after reproducing the baseline (dev: 55.55% agreement, cross-entropy 1.3719) and before fitting any edit.*

**Reading of the term.** Treat the trained weights as a program and edit it directly: closed-form or convex solves for a
layer, gains on existing parts, hand-programmed units, checkpoint directions. No end-to-end training run.

**Model.** `weights/n9_full_ema`; the 1M `weights/l1long_d14_ema` as a replication if an edit works.

**Why there may be room.** The policy was trained on a mix of 80% the 4M teacher's distribution (T4, 2422 Elo) and 20%
Stockfish's. That helps early in training, but the finished 9M (2459) is stronger than its teacher.

## Edits

- **E1 readout re-solve.** Freeze everything below the final norm; re-solve the policy readout (`pq`, `pk`: 16,448 numbers) for
  Stockfish's distribution over legal moves, with a ridge penalty pulling towards the original weights. The logit is linear in
  each matrix given the other, so each block is a convex problem.
- **E2 gains.** One multiplier per attention head (104) and per MLP (13): solve the 117 numbers by damped Gauss-Newton.
- **E3 last MLP output matrix + readout.** As E1, plus the last MLP's `down` matrix (131,072 numbers): the part that "makes the final
  call" (A9, A10).
- **Controls.** A random edit of the same per-matrix norm; and the same solve towards the *teacher-free but wrong* target (Stockfish
  distributions shuffled among each position's legal moves) is not needed if the random edit is clearly harmful.

## Data

Fit: the head of the public Lichess evaluation dump (578,256 positions), minus puzzles and minus every board in `val.npz`.
Most were probably in the 9M's own training set. Selection (ridge strength, step length, which edit): `dev`, dev puzzles.
Report: `test` (10,000) and test puzzles (first move), once per selected edit. `reserve` is not touched.

## Success rules

1. **Screen (test).** Paired against the unedited model: agreement up with a 95% bootstrap interval above 0, cross-entropy
   down, puzzles not down by more than 0.5 points. At most one selected version of each edit goes to test.
2. **Elo (the claim).** The best edit by dev plays the unedited model head to head, one pass each, 2,000 new openings from the same
   source as protocol v2 (`8moves_v3`, excluding the 150 in use) with both colours = 4,000 games. Success: the 95% interval, computed
   over opening pairs, is above 0. No early stopping, no second edit swapped in on the same openings.
3. **Protocol v2** for both models on this machine, for the usual scale. About ±25 each, so descriptive only.

A failure of rule 1 or 2 is reported as such.

**Amendment, same day, before any fit.** Stockfish's `8moves_v3` book is not reachable from this session. The 2,000 openings are
instead balanced early positions (26-31 men, win probability 0.45-0.55, not in check) from the last 100,000 rows of the
fit file, which no edit is fitted on: `openings_ws.epd`, built by `tools/ws_book.py` before any game.
