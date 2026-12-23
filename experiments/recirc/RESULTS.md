# RECIRC results: training-free recirculation does not help the 9M model

Design and rules: `DESIGN.md` (with its amendment). Tool: `tools/recirc.py`. Raw numbers: `recirc_n9.json`.
Model `n9_full_ema`; CPU, about 1.5 hours, no cloud spend.

## Sweep (dev: 2,000 validation rows)

96 settings (the design's count of 88 was a miscount; the grid is as written): source layer s ∈ {7, 9, 11,
12, 13}, destination d ∈ {2, 3, 4, 5, 7} with d < s, alpha ∈ {0.05, 0.1, 0.2, 0.3}. Baseline: 55.55%
agreement with Stockfish's best move, cross-entropy 1.3719.

- 25 of 96 settings raise agreement; the best by +0.45 points (s = 12, d = 5, alpha 0.1). On 2,000 rows that
  is within noise.
- **All 96 raise the cross-entropy**, i.e. the policy's distribution gets worse every time. Larger alpha hurts
  more (down to −3.5 points of agreement at alpha 0.3).
- Dev puzzles for the 8 settings with the best dev agreement: −0.16 to +0.04 points (baseline 90.6%).

## Held-out test (10,000 validation rows; 5,049 test puzzles, first move)

Baseline: agreement 56.84%, cross-entropy 1.3404; puzzles 90.39% (visible 97.5%, consequence 83.4%).

| Setting (s, d, alpha) | Agreement | Cross-entropy | Puzzles | Consequence puzzles | Control: agreement / CE |
|---|---|---|---|---|---|
| 12, 5, 0.10 | −0.38 | +0.0115 | +0.00 | −0.38 | −1.69 / +0.0406 |
| 7, 4, 0.05 | −0.12 | +0.0019 | −0.14 | −0.58 | −0.31 / +0.0113 |
| 7, 5, 0.05 | −0.25 | +0.0027 | −0.06 | −0.29 | −0.43 / +0.0123 |

(points; the control feeds back the state of a different position, the same size of perturbation with the wrong
content.)

## Verdict

**Rule for games: not met** (it needed ≥ +1.0 agreement and ≥ +1.0 puzzles on test). Nothing spent.

The feedback is not meaningless: the right position's state hurts about 3 to 4 times less than another
position's (the control). But it never helps. The 9M model's late layers do carry information the middle
layers lack (the "found then discarded" failures), yet adding it back without training only perturbs a stack
that was never trained to read it. The paper's own gains on language models were modest; on this model there
are none. A trained version (the network learning to use its own late state, like our refinement arm) is what
DIFF20's R arm already measures: +29 Elo for a second pass.
