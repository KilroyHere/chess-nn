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

## A15b. Design of a fresh sample for *deeper* twins (written after the A15 result below was seen, before any A15b network measurement)

A15's *deeper* split passes its rule on the mean but not convincingly: 63 cases, median near 0, M moves more than its twin in 56% (43–67%),
and the subset where R is harmless if M is skipped is not distinguishable from 0. Adding to that sample after seeing it would not be fair, so:

- **New positions**: the 10,000 `test` rows and the 5,000 `dev` rows A14 did not use (`reserve` stays untouched).
- **Cases built around the twin** (`tools/deeper_data.py`): one *deeper* same-piece twin T per case; the edit must lift M by ≥ 0.15 and move T by < 0.05, the control must move neither.
- **Beyond local geometry** if, in both models, all three hold: M − T above 0 (95% interval); leak ≤ 40% with the interval's upper end below 75%; M rises more than T in
  over half of the cases (interval above 50%).
- **Not shown** if M − T includes 0 or leak ≥ 75%. Anything else: *partly*.
- The same numbers are reported for the strict subset (R harmless if M is skipped, not in check). A15 and A15b are not pooled.
