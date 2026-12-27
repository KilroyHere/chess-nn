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

---

# Results (2026-12-27)

**The hypothesis is refuted.** The network can tell sound from unsound sacrifices, and its last MLP is where that judgement
gets much sharper. It is a check, not a blunt veto. The average penalty on sacrifices exists and is localised, but it is
about the right size for ordinary positions.

991 pairs (653 `dev`, 338 `test`). Intervals are 95% bootstrap.

| Pre-set rule | 9M | 1M | Verdict |
|---|---|---|---|
| *Localised*: ≤ 32 units carry ≥ 50% of the bias | 8 of 512 units: 58%; one unit (92): 25%; 32 random units: 4–27% | 8 of 160: 68%, but 32 random units: 29–44% | met; clearly so only in the 9M |
| *Blunt*: sound-minus-unsound effect < 25% of the penalty (4.2 logits) | +5.76 (5.33–6.18); +3.28 for pairs within 2 logits beforehand (n 98) | +4.88; +2.60 (n 90) | **not met** |
| *Cannot tell*: no layer beats board facts by ≥ 5 points | layer 12: 96.7% vs 78.7%, +18 points (14–22) | layer 13: +18 points | **not met** |

**Effect of the last MLP on a sacrifice's logit (9M, test pairs):** sound +4.20, unsound −1.55. Sound is ranked above unsound in
97.6% of pairs before it and 98.8% after. A linear probe's edge over board facts grows steadily from layer 3 (+8 points) to
layer 10 (+18).

**Harder test, added after seeing the above.** The pairs are easy, since the unsound move is often a plain blunder. So: every sacrifice the
network gave ≥ 10% before its last MLP, in 4,000 other `test` positions (811), scored by Stockfish.

| Moves seriously considered | Unsound | AUC sound vs unsound, before → after the last MLP | Mean probability, sound | Mean probability, unsound |
|---|---|---|---|---|
| sacrifices (335 sound, 321 unsound) | 40% | 0.73 → **0.88** (+0.15, CI 0.12–0.18) | 26% → 30% | 16% → **6%** |
| other moves (639 sound, 76 unsound) | 9% | 0.67 → 0.78 (+0.12, CI 0.06–0.17) | 29% → 41% | 18% → 19% |

**The penalty is calibrated.** The constant on all sacrifices that best fits Stockfish on `dev` is −0.13 logits (1M: −0.03), i.e. nothing to correct.
Adding +1 raises accuracy on puzzles solved by a sacrifice (80.4% → 88.5%) but worsens other puzzles (91.9% → 90.7%) and ordinary positions (cross-entropy
1.369 → 1.385). Puzzles are chosen because the trick works, so there the same caution looks like a flaw.

**Removing the units is not a fix.** The top 32 units carry 97% of the bias. Without them: sacrifice puzzles +2.4 points, other
puzzles −1.3, agreement with Stockfish −1.6 (n 688, 1,500, 2,000). Unit 92 alone can go at no measurable cost, and no gain.
In the 1M, removing the whole last MLP does not help sacrifice puzzles at all (72.7% → 70.1%).

## What this changes

- A10 and A12 read the last MLP as a "learned safety prior" that overrides good sacrifices. The measurements stand, but the reading
  came from failures and puzzles. On ordinary positions the same component is what separates good risks from bad.
- No training run aimed at this "bias" is justified.
- What is left to explain is *how* the last MLP knows. The information is linearly present by layer 10. Whether it comes from the
  opponent's reply is open (since answered: yes, [A14](A14_reply_test.md)); A11's "reply not used" rests on one kind of test and now looks less secure.

## Caveats

- "Sound" in the pairs means Stockfish's best move, so it differs from the unsound move in more than soundness. The harder test does not have this
  problem, but was designed after seeing the first results.
- SEE ignores pins and anything off the to-square. Stockfish 16 at depth 12 sets the labels.
- "Can tell" means on average: 20% of sacrifice puzzles still fail in the 9M.

Code: `tools/sacrifice_data.py`, `tools/safety_units.py`, `tools/safety_pairs.py`, `tools/safety_tempting.py`; data `sacrifice_pairs.jsonl`,
results `safety_*.json`.
