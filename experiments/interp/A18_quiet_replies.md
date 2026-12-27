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

---

# Results (2026-12-27)

**The network knows quiet replies and marks them in the usual place with the usual parts, but the mark is about half as strong and the heads that normally pick it up look much less.** 30,000 positions gave 316 quiet and
390 forcing cases (test: 106 and 130). Intervals are 95% bootstraps.

| Test cases | 9M quiet | 9M forcing | 1M quiet | 1M forcing |
|---|---|---|---|---|
| 1. M's logit, rescue − control, per point of win probability | 2.9 | 4.7 | 2.5 | 4.7 |
| 1. Ratio quiet / forcing | **0.62** (0.30–1.10) | | **0.53** (0.21–0.99) | |
| 2. Effect of the reply's landing square after layer 7 (1M: 8), logits | **0.41** (0.27–0.55) | 0.84 (0.61–1.06) | 0.42 (0.30–0.56) | 0.94 (0.71–1.17) |
| 2. Effect of the victim's square, same layer | 0.02 (−0.01 to 0.06) | −0.02 | 0.03 (0.00–0.07) | |
| 3. A16's 12 writers, share of the landing-square effect | **123%** (110–140) | 88% | 122% (107–141) | 98% |
| 3. A16's 8 movers, share of the transfer | **25%** (17–36) | 68% (59–76) | 38% (28–49) | 76% (70–82) |
| 3. 8 movers chosen on quiet *find* cases | **45%** (35–55) | 25% (21–29) | 58% (48–68) | 41% (35–47) |
| 4. One move later, the network itself plays the reply | 93% (87–97) | 98% | 90% (84–95) | 97% |

Random sets give 2–3% in row 3.

**Against the rules**
1. *Underweighted?* Met in the 1M, **not met in the 9M** (interval reaches 1.10). On all cases pooled, which was not the planned test, both are below 1: 0.66 (0.44–0.92) and 0.60 (0.38–0.86). Likely, not proven, for the 9M.
2. *Where?* **Same place** in both: the square the reply lands on. The piece it threatens carries nothing at that stage, and little later (0.06–0.09 at layers 8–13 of the 9M).
3. *Same circuit?* **Writers: the same** (10 of 12 shared in the 9M, 9 in the 1M). **Movers: not A16's.** By the rule that is *different parts* in the 1M (58%) and *spread out* in the 9M (45%, just under the bar).
4. *Does it know the reply?* **Yes.** Once it is the opponent's turn it plays the quiet refutation in 90–96% of cases, almost as often as a forcing one.

## Why the signal is weaker

- **A fainter mark.** For a similar gain in win probability (0.26 and 0.28), what is written on the landing square is worth about half as much.
- **The usual readers look away.** The heads that find danger by content give the landing square a third of the attention, or less: L13.5 0.14 against 0.40, L8.5 0.09 against 0.25, L10.8 0.07 against 0.20. The mark they look for fits a
  piece about to be taken; here the square is empty. They still react to the reply being switched off, at a lower level.
- **Other heads do part of the work.** L9.5, L8.4, L8.8 and L11.1 (1M: L11.5, L13.3, L10.8) look at the square two to three times as much for quiet replies as for forcing ones. But most of them look nearly as much when the reply is switched
  off (L9.5: 0.08 and 0.07), so they seem to be watching the square, not reacting to the danger.
- **Not explained by how direct the threat is.** Quiet replies that threaten something at once and those that only defend or improve get the same response (3.4 and 3.2 logits per point, 153 and 163 cases).

**Correction to A16.** It said quiet replies mostly bypass the circuit. The first half (writing the danger) is the same; only the carrying differs.

## What this suggests

The gap is in *using* the reply one move early, not in knowing it. The network has the answer at its next step, which is why a shallow search repairs such mistakes (A3). It also makes a testable training idea: positions whose
refutation is quiet, or a loss that asks the network for the opponent's reply. Nothing here shows that this would help; an earlier look at mistakes (A12) found little that is easy to exploit.

## Limits

- Quiet and forcing cases differ in more than the reply; only the gain in win probability is corrected for, and landing on an empty square goes with being quiet by definition.
- Row 4 looks only at cases with a single clear refutation, which are easier to find than quiet moves in general.
- 106 quiet test cases: the 9M's ratio needs about three times as many to be settled.
- The attention figures and the pooled ratio were looked at after the main result.

Code: `tools/quiet_data.py`, `tools/quiet_test.py`, `tools/quiet_desc.py`; data `quiet_edits.jsonl`; results `quiet_test_*.json`.
