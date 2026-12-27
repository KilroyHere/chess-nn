# A13. The safety bias: where it lives, and whether the network can tell good sacrifices from bad ones

## Design (written 2026-12-27, before any result)

**Hypothesis.** The 9M cannot work out in one pass whether a risky move survives the opponent's reply, so its last MLP
applies a blunt "don't lose material" penalty to sound and unsound sacrifices alike.

**Sacrifice.** A legal non-king move whose static exchange evaluation (SEE: best play in captures on the to-square,
x-rays included, pawn 1, knight and bishop 3, rook 5, queen 9) is ≤ −1. This replaces A10/A12's "en prise" test, which also counts even trades.

**Pairs.** Validation positions (`dev` 20,000, `test` 10,000) whose Stockfish-best move is a sacrifice (*sound*), each with
another sacrifice in the same position that loses ≥ 0.10 win probability (*unsound*, Stockfish 16 depth 12), chosen
closest in SEE, then in check / capture status. The model plays no part in the selection.

**Part 1, where.** Attribute each legal move's logit to the last MLP's 512 units (dev), regress on "sacrifice" with position
effects and controls (log-probability without the MLP, capture, check, piece), rank units, then ablate the top k exactly on
held-out data against random units.
- *Localised* if ≤ 32 of 512 units account for ≥ 50% of the bias on held-out positions.

**Part 2, can it tell.** On test pairs:
- (a) penalty: the last MLP's effect on sound minus unsound sacrifices. *Blunt* if the difference is < 25% of the
  overall sacrifice penalty.
- (b) probe: linear probe for sound vs unsound on the residual at the move's squares, by layer, scored within pairs, against a
  baseline of board facts (SEE, piece, check, capture, attack counts). *Cannot tell* if no layer beats the baseline by ≥ 5 points.
- The hypothesis stands only if both (a) and (b) hold. If (b) fails, the knowledge is there and the question is why it is not used.

**Also reported.** Whether the bias is miscalibrated: the constant added to all sacrifices' logits that best fits Stockfish on dev,
and its effect on test.
