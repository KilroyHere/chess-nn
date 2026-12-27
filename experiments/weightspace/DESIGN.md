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

**Amendment 2 (after E1's first dev reading, before E2, E3 or anything on test).** E1 on 25,000 positions improved dev cross-entropy by
only 0.0006 and did not raise agreement, so the readout holds little of the teacher. The published games show that few points are lost to poor
technique (23 of 900 games drawn from 3+ points up). Added:
- a second objective for every edit: cross-entropy + mu x expected regret, regret being the win probability a move loses against the
  best one (moves outside the stored top five are charged the fifth's value, a lower bound);
- dev regret as a selection measure next to cross-entropy (both on 20,000 dev rows);
- E2 extended to per-unit gains (13 x 512 MLP units), same solve.
Rule 1's agreement uses the project's definition (`tools/hooked.score`). `tools/ws_solve.py` counts any move tied for best as agreement, so its
figure is about 8 points higher; it is for ranking edits only.

**Amendment 3 (nothing has touched `test` yet).** The user pointed to [dspy-wsp](https://github.com/cmpnd-ai/dspy-wsp) and the work behind it,
*Sparks of Weight-Space Programming* (Takehi, Teoh, Zhang, Khattab, 2026). That fixes the meaning of the term, and it is stricter than the reading above:
a writer (here, the Claude session) finds a failure mechanism and edits the weights by hand. For the **main edits, W1, W2, ...**:
- no gradients, no optimiser, no iterative fitting to a loss; the policy readout, value head, embeddings and final norm stay as they are;
- diagnose on fit rows, show the mechanism causally, choose strength from a short dose-response on dev (every strength tried is reported);
- controls: the same edit with its trigger scrambled (same size, wrong condition).
Departure from the package: no pass budget (the model is small and local); every dev evaluation is logged instead.

**E1 (and E3, if run) become the gradient-fitted baseline**, not the result: L-BFGS uses gradients and rewrites the readout. E2 is dropped as a main edit for the same reason.
Success rules 1-3 are unchanged and apply to the best W edit. If no W edit beats dev, that is the finding, and E1 may still be played as the baseline.

E1 on dev so far (20,000 rows; base cross-entropy 1.3309, regret 0.00400): 100,000 fit rows, ridge 1e-5: 1.3260, regret 0.00391, agreement +0.08 points.

**W1 (written before its first exact evaluation).** Measured per-component gradients (`ws_gains.py`, used as an instrument; fit rows and dev rows 8,000-16,000
agree, r = 0.85) say one coherent thing: layer-2 attention is slightly too loud and MLPs 2-9 slightly too quiet. Edit: MLP 2-9 outputs x (1 + a),
layer-2 heads x (1 - a), a in {0.05, 0.1, 0.2}; control: the reverse at a = 0.1. Exact, paired, on dev rows 0-8,000. The package would refuse this as
rescaling whole tensors; it is kept because the diagnosis, not a knob search, picked it. To go to test and games it must improve cross-entropy with
its interval clear of zero and not worsen regret.

**W1 on dev, and what is frozen (written before `test` and before any game).** Dev rows 0-8,000, change in cross-entropy (millinats, +/- s.e.): a = 0.05: -2.15 +/- 0.69;
0.1: +2.20 +/- 1.36; 0.2: +28 +/- 2.7; reversed 0.1: +26 +/- 1.4. E1 (ridge 1e-5, mu 0): -5.68 +/- 1.01. Earlier single-head tries (L2.5, L2.6) did nothing.
- `n9_W1` = W1 at a = 0.05: the main edit. `n9_E1` = the gradient-fitted baseline. Each is scored once on `test` and on the test puzzles.
- W1 then plays the 4,000 games of rule 2 whatever the screen says (agreement is too coarse to see an effect this small). E1 plays the unedited
  model on the same openings, as the baseline, reported separately. No other model is played.
