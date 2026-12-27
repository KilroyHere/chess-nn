# A19. Does the original Pawn use the opponent's reply?

## Design (written 2026-12-27, before any result)

Dubray (*Right Board, Wrong Move*, December 2026) studies Pawn (0.94M parameters, 8 × 96, no told board relations) and finds that the opponent's reply "carries almost no weight in the choice": blanking, resampling or
patching the reply's square barely changes the move's probability. A14 finds that our networks do use the reply. Two explanations: the networks differ, or the tests do. His tests take the reply on Pawn's *own chosen line*,
where it seldom refutes the move; that is also where our A11 found nothing. Here Pawn gets our test, and all networks get his.

**Networks.** Pawn as released (weights from this repository's history, `2d2863b^`); `keys180_final` (ours, 0.98M, about the same number of training positions as Pawn, told relations, no teacher); `l1long_d14_ema`; `n9_full_ema`.

**Tests and rules**
1. *Our test* (A14's 561 reply and 268 static cases): rescue − control of M against the best move. **Pawn uses the reply** if this is above 0 (95% interval) and its response per point of win probability is ≥ 25% of the
   static one; below 10%: *effectively not*; between: *weakly*. The same marks as A14 rule 1.
2. *Where*: give R's landing square its original content in the rescue run, by layer. **Held on the landing square** if some layer undoes ≥ 10% of M's rise, with the interval above two matched other squares.
3. *His test*: replace one square's token by its average for that square (blanking), after each layer, on the original boards. (a) The network's own top move and the square of its own best answer to it. (b) The refuted
   move M and the square where R lands. **The tests differ** if in Pawn (a) stays within 0.1 of a matched control square while (b) raises M's log-probability above its control.
4. *One move later*: how often each network, as the opponent, plays R.

The cases were chosen with the 9M's top moves, so M may be less tempting to the other networks. Logits are on different scales, so networks are compared by ratio to static cases only.

---

# Results (2026-12-27)

**Pawn uses the opponent's reply, almost as much as our networks do, and holds it on the same square. The disagreement comes mainly from the test, not the network.**

| 561 reply cases, same positions | Pawn | Ours, early 1M | Ours, 1M | Ours, 9M |
|---|---|---|---|---|
| Layers; told attack relations; teacher | 8; no; no | 8; yes; no | 14; yes; yes | 13; yes; yes |
| Rescue − control, logits | +2.43 (2.18 to 2.69) | +2.86 (2.58 to 3.14) | +3.14 (2.85 to 3.44) | +3.41 (3.12 to 3.71) |
| Response relative to static cases | **66%** (58–76) | **69%** (60–79) | **69%** (60–78) | **71%** (63–80) |
| Danger on the reply's landing square, at its peak | 55% (50–60), after 5 | 49% (45–54), after 5 | 48% (44–52), after 8 | 48% (45–52), after 7 |
| Our move's landing square, last layer | 41% (35–47) | 25% (20–30) | 23% (18–27) | 23% (18–28) |
| Blanking the reply's square: refuted move, at its peak | +1.48 (1.25 to 1.72) | +1.80 (1.62 to 1.96) | +2.08 (1.89 to 2.28) | +2.15 (1.97 to 2.33) |
| Same, for the network's own top move, over all layers | −0.30 to −0.09 | −0.04 to 0.00 | −0.01 to +0.03 | −0.02 to +0.01 |
| Plays the refutation one move later | 90% (87–92) | 92% (89–94) | 95% (93–97) | 96% (94–98) |

Shares are of M's rise against the best move (a different yardstick from A14's strict cut). Blanking rows are changes in log-probability, less that of a matched other square. Intervals are 95% bootstraps.

**Against the rules**
1. *Pawn uses the reply:* **yes.** 66% (58–76) of the static response, bar 25%. M rises in 85% of cases.
2. *Held on the landing square:* **yes.** 55% (50–60) after 5; other squares 0%.
3. *The tests differ:* **mostly.** Blanking raises the refuted move by up to +1.48, but moves Pawn's own top move by only −0.30 to −0.09. The rule asked for that to stay within 0.1 at every layer. It does after layers 5–7 only,
   so the rule as written is not met. In our three networks it stays within 0.05 everywhere.
4. *One move later* every network plays the refutation in about nine cases of ten.

## Reading

Dubray's null result is about the reply on Pawn's own chosen line. Such a move usually survives its best reply, so removing the reply changes little; we found the same in our networks (A11). When the reply decides whether the move is good, Pawn weighs it.
His other findings fit ours: Pawn finds most refutations when it plays the other side, and its misses are not misreadings of the board.

It also matters for our circuit: a network that is not told the attack relations puts the danger on the same square and hands it on in the same order. So that layout is not an artefact of our told relations.

## Limits

- The cases come from the 9M's top moves; each was a plausible move there, not necessarily for Pawn.
- We did not trace Pawn's heads, repeat his probes, his injection test, or his cases of moving into an attack (our *static* class is closest).
- Pawn's weights are the released ones, run in 32-bit in this project's PyTorch port. As a check, it solves 74.61% of the 10,000 puzzles for which its author reports 74.6%.

Code: `tools/pawn_reply.py`; results `pawn_reply_*.json`.
