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

---

# Results (2026-12-27)

**The network's judgement of a move does depend on the opponent's reply. All three rules are met, in both models. This overturns
A11's "readable but not used".** Data: 15,000 `dev` validation positions gave 561 *reply* and 268 *static* cases. Intervals are 95% bootstrap.

| Rule | 9M | 1M |
|---|---|---|
| 1. Reply class: rescue − control, logits | **+3.41** (3.12–3.73), up in 89% of cases | +3.14 (2.86–3.45), 87% |
| 1. Sensitivity per point of win probability, against the static class (bar: 25%) | **71%** (64–80%) | 69% (61–78%) |
| 2. Added by the last MLP | +1.86 (1.67–2.06), over half | +1.54 (1.37–1.73) |
| 3. Undone by restoring R's two squares (bar: 10%; matched bystanders ≈ 0) | **52%** after layer 7 (48–56%) | 48% after layer 9 (44–52%) |

The control edit alone moves the margin by only −0.17. After the rescue the 9M prefers M to B in 38% of cases, where Stockfish does in 43% (before: 9%).

**Stricter cut, added after the main result.** Rules 1–3 leave a loophole: in many cases R was already a threat, so the network might only be reading the
present board, and part of the margin is B moving. So: only replies that do no harm if M is skipped (164 cases; in 44 R is not even
legal before M), and M's logit against the other legal moves, B left out.

| | 9M | 1M |
|---|---|---|
| M's logit, rescue − control | **+1.95** (1.49–2.37), up in 79% | +1.77 (1.33–2.18), 78% |
| … R illegal before M (n 44) | +2.17 (1.32–2.94), up in 82% | +1.94 (1.07–2.69), 89% |

Share of M's rise undone by putting the original board's residual back on one square, after layer:

| Square | 3 | 5 | 7 | 9 | 11 |
|---|---|---|---|---|---|
| **R's to-square** (9M) | 22% | 61% | **95%** (74–130) | 39% | 20% |
| **M's to-square** (9M) | 0% | −1% | 1% | 37% | **51%** |
| R's from-square (9M) | −6% | −8% | −8% | −6% | −4% |
| two matched bystanders (9M) | −1% | −1% | −2% | −1% | 0% |
| R's to-square (1M, 14 layers) | 19% | 47% | 83% | 92% | 35% |
| M's to-square (1M) | 0% | 1% | 2% | 7% | 42% |

**Reading.** What the refutation would hit is worked out on the square it would land on (layers 3–7 in the 9M). It is then handed to the
square M is going to (layers 8–11), where A5 found decisions collect, and the last MLP turns it into a verdict. That is the source A13 was missing.

**Where it is weaker.** Quiet replies (no capture, no check): 79% of cases respond, against 93% for captures. Replies that only work because of M carry about 60% of the
sensitivity of replies that were already threats. So "underweights the reply" is fair; "ignores it" is not.

## Why A11 missed it

A11 averaged out the reply's square in puzzles the network *solves*. There the reply does not refute the move, so there was little to
lose. Here the reply decides whether the move is good, and only that is changed.

## Caveats

- This shows that the reply's consequences are represented at its square and used. It does not show that the network simulates a move and
  then an answer. "This square stops being covered if that piece leaves" would look the same.
  *Tested since in [A15](A15_lookahead_or_pattern.md): the effect is specific to the move, not the piece.*
- Moves were taken from the 9M's own top choices (the 1M was tested on the same set), and both signs of edit come from the same positions, so selection cannot favour rescue over control.
- Cases have a single refutation and a one-piece fix. Messier positions may behave differently.
- The strict cut was designed after the main result; its shares are ratios of sums and noisy at n 164.

Code: `tools/reply_data.py`, `tools/reply_test.py`, `tools/reply_strict.py`; data `reply_edits.jsonl`; results `reply_test_*.json`, `reply_strict_*.json`.
