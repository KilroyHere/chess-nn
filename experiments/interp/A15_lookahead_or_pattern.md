# A15. Is the reply worked out per move, or is it a learned "trouble if this piece leaves" pattern?

## Design (written 2026-12-27, before any result)

**Cases.** A14's 561 *reply* cases (original, rescue and control boards). For each, twins M′ of the refuted move M:
- *same piece*: M′ starts from M's from-square and lands elsewhere;
- *other piece*: M′ starts elsewhere (benchmark).
A twin is legal on all three boards, has SEE ≥ 0 unchanged, is ≥ 0.12 win probability better than M on the original board (R does not refute it), and its
value moves < 0.05 on the rescue and control boards (Stockfish 16, depth 10). So the edit should matter for M and not for M′.

**Measure.** Effect = logit on the rescue board minus the control board, against the other legal moves (M, B and all twins left out).
Leak = effect on M′ / effect on M; twins averaged within a case.

**Rules (same-piece twins).**
- Leak ≥ 75%: *a pattern about the piece*. Leak ≤ 40%, with M − M′ above 0 (95% interval): *worked out per move*. Between: *mixed*.

**How far does it go?** Same-piece twins are split by why R fails after M′:
- *geometric*: R is illegal, we cover its square with more pieces than after M, M′ captures its piece, or M′ checks: one glance at the reply's square is enough;
- *deeper*: none of these, so R is playable and just as well covered, and still not good enough.
If leak ≤ 40% also holds for *deeper*, the network goes beyond local geometry. If only for *geometric*, call it a good learned rule about squares.

**Route.** Put the original residual of R's to-square into the rescue run (after layers 3–9) and compare the drop for M and for same-piece M′.

What this cannot settle: whether anything like playing the moves out happens inside. It tests whether the answer is specific to the move.

---

# Results of A15 (2026-12-27)

**The answer is specific to the move, not to the piece.** Switching the reply off lifts M and does not lift other moves by the same piece, in both models.
125 cases have a same-piece twin (123 usable: at least one other common legal move), 165 an other-piece twin. Intervals are 95% bootstrap.

| Rescue − control, logits | 9M: M | 9M: twin | 9M: M − twin | 1M: M − twin |
|---|---|---|---|---|
| Same piece (n 123) | +0.98 | −0.89 | **+1.87** (1.41–2.34) | +1.64 (1.23–2.05) |
| … R harmless if M is skipped (56) | +1.44 | −0.14 (−0.62 to 0.34) | +1.58 (0.96–2.27) | +1.39 (0.84–1.97) |
| … *geometric* twins (71) | +1.24 | −1.64 | +2.88 (2.30–3.49) | +2.63 (2.11–3.16) |
| … *deeper* twins (63) | +0.64 | 0.00 | +0.64 (0.19–1.11) | +0.45 (0.03–0.88) |
| Other piece (165) | +0.86 | −1.65 | +2.51 (2.02–2.98) | +2.30 (1.80–2.80) |

- **Rule: worked out per move.** Same-piece leak is −91% (interval −235% to −35%; 1M −81%, −214% to −28%), far below the 40% bar.
  The twins *fall* because many of them were good for dodging R; where R is no threat until M is played they stay put.
- **Route.** Restoring R's to-square after layer 7 takes 0.83 off M and nothing off the twin (−0.44, so it rises): the signal on the reply's
  square is applied to the move that allows it. Same in the 1M (0.69 and −0.25 after layer 9).
- **The *deeper* split passes on the mean only.** Its median is +0.26, M moves more than its twin in 56% (43–67%), and the harmless-if-skipped
  subset (33) gives +0.52 (−0.17 to 1.23). Not a safe basis for a claim, hence A15b.

---

## A15b. Design of a fresh sample for *deeper* twins (written after the A15 result above was seen, before any A15b network measurement)

A15's *deeper* split passes its rule on the mean but not convincingly: 63 cases, median near 0, M moves more than its twin in 56% (43–67%),
and the subset where R is harmless if M is skipped is not distinguishable from 0. Adding to that sample after seeing it would not be fair, so:

- **New positions**: the 10,000 `test` rows and the 5,000 `dev` rows A14 did not use (`reserve` stays untouched).
- **Cases built around the twin** (`tools/deeper_data.py`): one *deeper* same-piece twin T per case; the edit must lift M by ≥ 0.15 and move T by < 0.05, the control must move neither.
- **Beyond local geometry** if, in both models, all three hold: M − T above 0 (95% interval); leak ≤ 40% with the interval's upper end below 75%; M rises more than T in
  over half of the cases (interval above 50%).
- **Not shown** if M − T includes 0 or leak ≥ 75%. Anything else: *partly*.
- The same numbers are reported for the strict subset (R harmless if M is skipped, not in check). A15 and A15b are not pooled.
