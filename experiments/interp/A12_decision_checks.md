# A12. Checks on A3/A10 before building on them, and a free gate for Phase B

Run on 2026-12-27 to decide what to do next. Code: `tools/decision_checks.py`, `tools/mistake_signal.py`,
`tools/mistake_signal_control.py`; numbers in the JSON files of the same names. CPU only.

**1. "Found then dropped" is real but not exploitable by reweighting layers.** The right move is top-1 at *some*
layer in 76.0% of validation positions and 96.4% of puzzles, against 60.1% and 90.4% at the last layer. But
re-rankers over all layers' tuned-lens scores (linear or small MLP, fitted on held-in data) change validation agreement by −0.3 to
−0.9 points and puzzle first moves by −0.2 to +0.5. Nothing in the layer scores says *when* to trust an earlier
layer.

**2. "The last MLP drops it" is partly built into the selection.** Share of failures fixed by removing it, by where the
solution was last on top: L12 60% (n 160), L10–11 39% (146), L1–9 25% (272), never 15% (349). Five random components
fix 16–24% of dropped failures. The claim holds for moves lost late, and hardly beyond the random control for the 47% lost at
layer 10 or earlier.

**3. The safety prior survives without selecting on failures.**
*(A13 changes the reading: the penalty is real but calibrated, and the same MLP separates sound from unsound sacrifices.)*
- All 10,000 puzzles: the last MLP raises the solution's margin by 0.89 ± 0.02 logits when the move is not en prise and
  0.33 ± 0.02 when it is. Removing it changes first-move accuracy 92.0% → 91.4% (n 7,845) and 84.9% → 87.5% (n 2,155).
- All legal moves of 1,000 ordinary positions: −3.4 logits on en-prise moves, +1.1 on the others. Among moves of similar
  probability without it, the gap is 3.6–4.9 logits below log-probability −2.5, 0.8 between −2.5 and −1, and none for the
  leading candidates (above −1).
- Size: +2.6 points on 22% of puzzles is about half a point overall, before the cost on ordinary positions.

**4. Phase B gate: do activations predict the network's mistakes beyond its outputs?** Cross-validated logistic
regression, AUC (validation: 282 mistakes, 2,500 others; puzzles: 927 failures, 2,000 successes).

| Inputs | Validation | Puzzles |
|---|---|---|
| simple board features | 0.637 | 0.769 |
| + the 9M's outputs (confidence, margin, entropy, value) | 0.752 | 0.922 |
| + the tuned-lens history of the played move | 0.742 | 0.922 |
| + the 9M's residual stream | **0.834** (+0.081, CI 0.060–0.103) | 0.932 (+0.010, CI 0.005–0.015) |

Control on validation: outputs + the **1M model's** residual and outputs 0.824; adding the 9M's residual to that, 0.833 (+0.009, CI
0.003–0.015). Most of the extra signal is shared by both networks, so it reflects positions this family finds hard, not
the 9M's own reasoning. (The two share a teacher and inputs, so shared blind spots are included in that.)

**Consequence for Phase B as proposed.** The mistake task has little 9M-specific signal to find, and the board-only arm must
not be shown the played move together with Stockfish's values, or the answer is given away. Redesign before paying for it.

**Caveats.** "En prise" is a one-move static test. Mean ablation can be off-distribution. The gate uses linear classifiers on
three layers; a better reader could find more.
