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
