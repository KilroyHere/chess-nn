# Weight-space programming on the 9M: results (2026-12-27)

**No edit made the network measurably stronger.** Two hand edits were tried. W1 (rebalancing attention and MLPs) scored +3.0 Elo (95% CI -4.6 to +10.6) over 4,000
games: not a gain by the rule set beforehand, and a gain above about 11 Elo is unlikely. W2 (amplifying the reply-refutation path) failed on dev and was not played.
The gradient-fitted baseline (readout refit) scored +5.5 (-1.7 to +12.6): also not significant, though it solves more puzzles.

Rules: `DESIGN.md`, `W2_DESIGN.md`. Raw tables: `results/`. All on 4 CPU cores, no paid compute. Millinat = 0.001 of cross-entropy; the pilot-to-full-run
improvement of about 41 millinats came with +92 Elo.

## Held-out results

Unedited: agreement 56.84%, cross-entropy 1.3404, puzzles 90.39% (10,000 `test` rows; 5,049 test puzzles, first move). +/- is one standard error.

| | Agreement (points) | Cross-entropy (millinats) | Puzzles (points) | Elo vs unedited (95% CI) |
|---|---|---|---|---|
| W1, hand edit | -0.17 +/- 0.14 | -1.45 +/- 0.65 | +0.06 +/- 0.14 | +3.0 (-4.6 to +10.6) |
| E1, readout refit with gradients | -0.23 +/- 0.17 | -4.14 +/- 0.89 | +0.61 +/- 0.17 | +5.5 (-1.7 to +12.6) |

Rule 1 (screen) fails for both: agreement did not rise. Rule 2 (Elo interval above 0) fails for both. Protocol v2 against Stockfish (rule 3, descriptive) was not run:
at about +/-25 Elo it cannot resolve differences this small.

## What was learned

1. **The network weighs simple chess concepts correctly.** 23 concepts (hanging pieces, checks, threats, sacrifices, ...) were tested as corrections to its
   move scores: all together, held-out gain -0.03 +/- 0.39 millinats. A small "avoid this" circuit has nothing to correct. The positive control, the
   network's own value of the position after the move, gives +8.3 +/- 2.2, so the test can see a usable signal. That signal needs lookahead.
2. **Where it errs.** Of 442 moves losing >= 5 points of win probability (about 6,300 positions), none missed a mate in one. By share of the loss: refuted by a quiet reply 42%,
   by another capture 26%, by a check 9%; plain hanging pieces 15%.
3. **W1.** Layer-2 attention is slightly too loud and MLPs 2-9 slightly too quiet. 5% helps cross-entropy a little, 10% does not, the reverse hurts a lot (+26).
4. **W2: the path is real, amplifying it does not help.**
   - Restoring only what the 56 heads of layers 6-12 carry from the reply's square to our move's square reproduces the whole effect (-0.65 of -0.62 logits).
     Six heads carry about half: L8.5, L10.8, L12.5, L9.7, L11.4, L8.7 (chosen on half the cases, held on the other half). This is new for the interpretability notes.
   - Prediction before editing: on 12,000 ordinary positions the signal is not under-weighted (-0.34 +/- 0.39 millinats for all six).
   - Mechanism rule, failed: on A15b's cases the refuted move did not fall against its twin (+0.04 +/- 0.06 at full strength; 40.1% -> 40.8% preferred).
   - Network rule, failed: cross-entropy gets worse in both directions (+1.5 at a = 0.5, +5.3 at a = 1, +1.7 at a = -0.5); random directions about 0.

## Limits

- W2 amplified one average direction per head, which holds only 18-32% of the change those heads carry. A richer, case-dependent edit was not tested, so
  this rules out this edit, not every edit of that path.
- Fit rows come from a newer Lichess dump with a slightly different mix from `val`, and were probably mostly in the 9M's training data. All choices were checked on dev.
- E1 used 100,000 fit positions. More data, or adding the last MLP, was not tried. W1's match says nothing about lookahead or MCTS play.
- Openings are balanced Lichess positions, not the protocol v2 book.
- W1's component diagnosis used gradients as a measuring instrument; the edit itself has one hand-set strength.
- The diagnosis run hit a time limit after about half its positions (rows are shuffled, so the shares are not biased by that).

## Reproduce

`tools/ws_data.py` (fit rows), `ws_feats.py` and `ws_solve.py` (E1), `ws_diagnose.py` and `ws_classify.py` (errors), `ws_bias.py` and `ws_bias2.py` (concepts), `ws_gains.py` and
`ws_gain_report.py` (component strengths), `ws_w2.py` and `ws_w2_edit.py` (W2), `ws_eval.py`, `ws_table.py`, `ws_puzzles.py`, `ws_match.py` (scoring and games).
W1 is `ws_eval.apply` with `M2..M9=1.05, L2.1..L2.8=0.95`.
