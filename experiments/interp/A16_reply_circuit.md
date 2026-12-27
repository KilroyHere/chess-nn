# A16. The reply circuit, head by head

## Design (written 2026-12-27, before any result)

A14 showed *where* the opponent's reply is weighed: danger builds up on the square the reply lands on (R-to, layers 1–7), passes to the square our move lands on (M-to, layers
8–11), and becomes a verdict. This asks *which parts do it*.

**Cases.** A14's 561 *reply* cases. A fixed random half finds the parts, the other half scores them. The 148 fresh A15b cases replicate. Everything is repeated on the 1M model.

**Measure.** M's logit against the other legal moves. In the rescue run (reply switched off), one part's output is replaced by its output in the original run (reply works). *Share* = drop in M's logit
/ total difference between the two runs, as a ratio of sums, with 95% bootstrap intervals.

| Stage | What is swapped | Compared with |
|---|---|---|
| 1. Writers | output of single heads and MLPs, at R-to only, layers 1–8 | restoring all of R-to after layer 7 (9 in the 1M) |
| 2. Movers | for a head reading from M-to or M's from-square: only what it reads from R-to | all such edges together |
| 3. Verdict | output of each head and MLP at M-to and M's from-square, from layer 8 on | restoring M's two squares after the last layer |

**Rules, on the held-out half.**
1. *Few writers*: at most 12 parts, chosen on the first half, give ≥ 50% of the R-to effect, and at least 3 times what random sets of the same size and layers give.
2. *Few movers*: at most 8 heads give ≥ 50% of the all-edges effect, and at least 3 times random sets.
3. *It is the route*: with R-to restored to its original (danger present), holding only the movers' edges at their rescue values removes ≥ 50% of the effect that passes through the R-to edges.
4. Failing 1 or 2 is reported as "spread out", with the number of parts needed for 50%.

Then, descriptively: what the writers and movers look at, and whether a told relation, the position table or content makes them look there.

**Limits set in advance.** Swapping parts between two similar boards keeps activations realistic, but parts can back each other up, so single effects need not add up. A circuit found this way explains
these single-refutation cases, not the whole of the network's play.
