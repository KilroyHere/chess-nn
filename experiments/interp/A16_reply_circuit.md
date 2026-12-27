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

---

# Results (2026-12-27)

**The reply circuit is small and readable where the reply takes or attacks something. All three rules are met on the held-out cases of the 9M.** Of 63 parts that could write the danger signal, 12 give 94% of it.
Of 208 head connections that could carry it, 8 carry 57%. On the fresh cases the writers hold up fully, but the movers are more spread out.

| 9M | Held-out half (276) | Fresh cases (147) | Random sets, held out |
|---|---|---|---|
| 1. Writers: top 4 / top 12 of 63, share of the R-to effect | 56% (51–61) / **94%** (89–100) | 47% / 107% | 5% (12 parts) |
| 2. Movers: top 8 / top 12 of 208, share of all R-to edges | **57%** (51–63) / 72% | 32% (22–42) / 58% (50–67) | 3% (8 edges) |
| 3. Danger kept at R-to, the 8 movers' heads held at their "no danger" outputs: effect removed | **82%** (71–96) | 37% (25–50) | 5% |
| Verdict: top 8 of 108 parts at M's squares, share of restoring those squares | 84% (78–91) | 91% (81–119) | 2% |

Rule 2 passes on held-out cases and would fail on the fresh ones with 8 heads; it takes 12 there.
*Differences from the design:* the 8 movers are 7 heads (L13.5 counts at both of M's squares). In rule 3 a mover's whole output at M's squares was held, not only its R-to part, and only from layer 8 on.

## The circuit

1. **See the attacker (layers 1–7, on the square where the reply lands).** Heads L1.2, L2.4, L4.6, L6.8 and L7.1 look from R-to back to the piece that will reply. They follow the *told* attack relation:
   35–64% of their attention goes to squares linked by an attack, which are 8% of the board. With the reply blocked, attention to the attacker falls from 13–32% to 6–11%, and moves to the piece that blocks or guards.
2. **Turn it into "danger here" (MLPs of layers 4–7, same square).** The MLPs of layers 7 and 6 are the two largest single parts (20% and 12%).
3. **Carry it to our move (layers 8–13).** L8.5, L10.8, L9.7, L9.8, L12.5, L11.4 and L13.5 read R-to from the square our move lands on. For most of them the pull is *content* (+2.4 to +3.0), not
   position or a told relation (≤ 0.2): they look for the danger mark wherever it is. The top one gives R-to 26% of its attention when the reply works and 10% when it does not.
4. **Verdict (mostly the last layer).** The last MLP at M's landing square is the largest part (30%), then L13.5 (16%).

## Two follow-ups (not planned in advance)

*Corrected by [A17](A17_per_move.md): the averages below hide large case-by-case differences, and where the heads look is the larger part of the per-move judgement.*

**The movers broadcast.** In the fresh cases they look at R-to nearly as much from the *unpunished* twin's square as from the punished move's (L13.5: 17.5% and 14.7%; L10.8: 9.6% and 10.0%), and
less from other landing squares. Yet A15 found that only the punished move is marked down. So most of the per-move judgement cannot come from *where* these heads look. It must arise in what is made of the message
at the move's own square, the natural next thing to trace.

**L13.5 is wider than A4 said.** A4 named it the "my queen is in danger" head. Here it carries 44% of the transfer when our queen stands on R-to (18 cases), but also 38% (28–46%) when another of our pieces does (102 cases), and
8% when the square is empty.

| What stands on R-to (held out) | Cases | Transfer, logits | Carried by L13.5 | By the other top movers |
|---|---|---|---|---|
| our queen | 18 | +1.74 | 44% | 24% |
| another piece of ours | 102 | +1.43 | 38% | 37% |
| reply gives check | 85 | +1.35 | 17% | 57% |
| empty, no check (quiet reply) | 71 | +0.57 | 8% | 9% |

*Refined by [A18](A18_quiet_replies.md): the writing half of the circuit is the same for quiet replies; only the carrying differs.*

**Quiet replies are the gap.** Their signal is weaker, and these heads carry only about a sixth of it. That fits A14, where the network responds least to quiet replies.

## The 1M model has the same circuit

| 1M (14 layers) | Held-out half | Fresh cases | Random sets, held out |
|---|---|---|---|
| 1. Writers: top 12 of 81 | **97%** (90–104) | 151% (119–199) | 5% |
| 2. Movers: top 8 of 224 | **66%** (60–72) | 42% (30–54) | 2% |
| 3. Effect removed by holding the movers' heads (layer 10 on) | **90%** (79–103) | 52% (37–71) | 6% |
| Verdict: top 8 of 126 parts | 77% (71–85) | 63% (47–82) | 5% |

- All three rules are met on held-out cases, and as in the 9M the movers cover less of the fresh ones.
- **Same roles, other heads.** The writers (L1.1, L3.2, L4.2, L6.8, L7.5, L8.8) look back at the attacker, with 33–54% of their attention along the told attack relation; blocking the reply cuts it from 13–26% to 6–15%.
  The last build-up MLPs (layers 8 and 9) are the largest writers.
- The three strongest movers (L13.7, L14.5, L10.2) find R-to by content (+2.1 to +3.0) and look there about half as much, or less, once the reply is off (25% to 8% for the top one).
- **The verdict is less concentrated in the last MLP:** 20% there and 15% in the MLP of layer 13.
- The two follow-ups (broadcast, what stands on R-to) were run on the 9M only.

## Limits

- Swapping the MLPs' outputs also carries what the heads before them brought in, so "heads look, MLPs turn it into danger" is an order of events, not a clean split of the credit.
- Shares are relative to the R-to effect. As a share of M's total rise they are unstable, because other squares push the other way.
- The circuit covers positions with one refutation that a single piece can switch off. "Mostly content" describes why heads look at R-to, not what is in the message.
- The parts were ranked one at a time; a different small set might do as well.
