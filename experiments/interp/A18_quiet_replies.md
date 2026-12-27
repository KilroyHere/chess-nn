# A18. Quiet replies: why does the network respond least to them?

## Design (written 2026-12-27, before any network measurement)

A *quiet* reply R refutes our move M without capturing or checking. A14: the network responds to fewer of them. A16: its reply circuit carries little of their signal. A *forcing* reply captures or checks.

**Cases** (`tools/quiet_data.py`). A14's recipe (one refutation, a one-piece *rescue* edit that stops it, a *control* edit that does not), looking for quiet replies among the network's top 8
other moves. *Find*: `dev` rows. *Test*: `test` rows. One row in four looks for a forcing reply instead, for comparison. Each case also records the follow-up F: the opponent's best next move
if we pass after R. Its landing square is the *victim* square. If passing costs us < 0.1 win probability more, the reply is *not a threat* (it defends, or improves).

**Questions and rules** (scored on *test*; both models)
1. *How much weaker?* M's logit (against the other legal moves), rescue − control, per point of win probability. Ratio quiet / forcing: *underweighted* if its 95% interval is below 1.
2. *Where is the danger held?* Restore one square's original content in the rescue run, after each layer: where R lands, where R starts, the victim, M's landing square, M's from-square, matched
   other pieces. *Same place* if R's landing square has the largest effect of all squares except M's own at layers 5–9 and it is above 0. *Elsewhere* if the victim (or another) has it. *Nowhere single* if none is above 0.
3. *Same circuit?* On quiet cases: the 12 writers and 8 movers found in A16, against sets of the same size chosen on the quiet *find* cases, and random sets. *Same circuit, weaker* if A16's sets carry ≥ 50% of the
   quiet R-to effect and edges. *Different parts* if they do not but the quiet-chosen sets do. Otherwise *spread out*.
4. *Does it know the reply at all?* Give the network the board after M, as the opponent: how often is R its top move, quiet against forcing? If the gap here is small but the gap in 1 is large, the
   knowledge exists one move later and is not brought forward. Descriptive.

**Limits set in advance.** Quiet and forcing cases differ in more than the reply (kind of position, size of the loss, how plausible M is); 1 corrects only for the size of the loss. Follow-ups come from Stockfish 16 at depth 12.
