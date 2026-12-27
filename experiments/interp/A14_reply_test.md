# A14. Does the network's judgement of a move depend on the opponent's reply?

## Design (written 2026-12-27, before any result)

A11 called the reply "readable but not used" from one test: averaging out one square. This is a stronger one.

**Material.** A plausible move M (among the 9M's top 5 other moves; amended before any result, for speed) that loses ≥ 0.15 win probability against Stockfish's best move B because of a reply
R (Stockfish's answer to M). Two classes:
- *reply*: R does not land on M's to-square and M loses nothing by static exchange (SEE ≥ 0), so M's own square gives no hint;
- *static*: R captures on M's to-square. The benchmark: how the network reacts when the danger is visible at M's square.

**Edits.** Relocate one bystander piece X (no king, not a piece of M, R or B, not onto or off their squares):
- *rescue*: M's value relative to B rises ≥ 0.15, so R no longer refutes it;
- *control*: the same X on another square, M's value relative to B changes < 0.04 and R is still the best answer.
Both keep M and B legal, M's capture and check status, whether we are in check and, in the reply class, M's SEE.

*Tightened after looking at example boards, before measuring the network:* R must be the only real refutation (without it M gains ≥ 0.12),
the rescue may not lift M more than 0.06 above that no-R value (so it stops R, and does not add a new threat), and X moves at most 3 squares.

**Measure.** logit(M) − logit(B), rescue or control board minus original board. Rescue minus control, paired.

**Rules.**
1. *The judgement depends on the reply* if, in the reply class, rescue − control is above 0 (95% interval) and, per point of win
   probability, at least 25% of the static class. Below 10%: "effectively not". Between: "weakly".
2. *The last MLP adds it* if the reply-class effect is larger with the last MLP than with it mean-ablated (interval above 0).
3. *It runs through the reply's squares* if copying the original board's residual at R's from- and to-square into the rescue run, after some layer,
   undoes ≥ 10% of the effect, and more than copying two matched bystander squares (interval above 0). Relations stay
   those of the rescue board.

Failing rule 3 with rule 1 met means the reply matters but is not held at its own squares.
