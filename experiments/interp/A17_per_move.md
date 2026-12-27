# A17. Where does the judgement become specific to one move?

## Design (written 2026-12-27, before any result)

A15: when the reply is switched off, the punished move M rises and its twin T (same piece, another landing square) does not. A16: the heads that carry the danger mark look at it almost as much from
T's landing square as from M's. So where do the two moves part?

**Cases.** *Find*: A15's same-piece twins (one per case). *Test*: the 148 fresh A15b cases. Both models.

**Set-up.** Start from the rescue run (reply off). Add the danger message: the change in every head's output at a square when only what it reads at R-to comes from the original run (reply works; A16's
edges). *Selectivity* = drop in M's logit minus drop in T's logit. No other moves are needed for this difference. All intervals are 95% bootstraps over cases.

**Tests and rules** (on the *test* cases; a rule must hold there to count).
1. **Which square?** Message into the two landing squares only, into the shared from-square only, into both. Reported as shares of the whole.
2. **Message or reading?** Swap the messages: T's square gets M's message, and the reverse. If T then falls by at least half as much as M does with the same message, the difference is *in the message*. If
   by less than a quarter, it is *in the reading*: the same words, understood differently. Between: both.
3. **Which parts read it?** Message in, but the MLPs (or the heads) at the two landing squares held at their rescue outputs. *Made by the MLPs* if holding them removes at least half of the selectivity.
4. **Few layers?** MLP layers ranked on the *find* cases; at most 3 should remove at least half on the *test* cases, or it is called spread out.

**Limits set in advance.** The message is frozen from single-layer swaps, so knock-on changes between layers are only partly included. A result of "in the reading" says where the difference arises, not
what the square knows that makes it read differently; that needs a follow-up.

---

# Results (2026-12-27)

**The two landing squares get different messages about the same danger, and the MLPs there turn them into different verdicts.** No single step does it all, and no small set of heads is responsible.

Test cases (147 fresh), drop in logits when the danger message is sent, 95% bootstrap intervals:

| | 9M | 1M |
|---|---|---|
| Whole effect of the danger at R-to: M / T | 0.65 / 0.07 | 0.42 / 0.17 |
| Message into the two landing squares only: M − T | **0.62** (0.43–0.81) | 0.43 (0.28–0.58) |
| Message into the shared from-square only: M − T | 0.04 (0.01–0.07) | 0.02 (−0.01 to 0.05) |
| M gets its own message / T's | 0.68 / **0.15** | 0.51 / 0.15 |
| T gets its own message / M's | 0.06 / **0.33** | 0.08 / 0.30 |
| T's drop / M's drop with the same message | **48%** (36–61) | 58% (46–71) |
| Selectivity removed by holding the MLPs at the landing squares | **90%** (86–94) | 82% (75–90) |
| … by holding the later heads there | 11% (3–19) | 10% (−3 to 20) |
| … by holding only the last MLP / the top 3 MLP layers | 59% / 76% | 45% / 68% |

**Against the rules**
1. *Which square:* the landing squares carry it. The from-square, which M and T share, adds almost nothing.
2. *Message or reading:* **both** in the 9M (48%, just under the bar of 50%), *in the message* in the 1M (58%). Either way the message matters most: with T's message M loses only a fifth to a third of what it
   loses with its own. The reading adds to it: given the very same message, M's square reacts about twice as strongly as T's.
3. *Made by the MLPs:* yes in both models. But holding them also removes most of M's drop itself (0.68 to 0.10). They turn the message into a verdict in general; they are not a separate "which move?" step.
4. *Few layers:* yes, the last 3 MLP layers give 76% and 68%.

## What makes the messages differ (follow-up chosen after the main result)

- **Only the looking differs.** What a head picks up at R-to is the same for every square that looks there, and that part carries the whole effect (0.61 of 0.62; the attention it displaces elsewhere carries 0.00).
  So the messages can differ only in how strongly each head looks.
- **It differs case by case, not on average.** L13.5 looks at R-to with 0.16 from M's square and 0.12 from T's, but in a single case the two differ by 0.09 on average; for L8.5 it is 0.17, 0.12 and 0.14.
- **Heads are tuned to different geometry.** From a square a knight's move from R-to, L9.7 gives it 28%, against 2% or less for lines, diagonals and unrelated squares. L8.1 and L12.2 respond along ranks and files (33%, 23%), L13.8 along diagonals (26%).
  L8.5 and L13.5 look from almost anywhere. So the mix of heads that fires says how the landing square relates to the danger.
- **It is spread out.** The 8 best heads on the *find* cases close 46% (30–59) of the gap on the *test* cases, against 16% for 8 random ones. In the 1M such a choice does not carry over at all (13%, random 34%).

## Reading

The network does not first decide "danger" and then "for which move". It writes the danger once, on the square where the reply lands. Every landing square looks there through heads tuned to different geometry, gets
its own mix, and its MLPs, mostly the last ones, judge that mix together with what the square already holds. This is a learned rule applied to all moves at once, in line with A15; there is no sign of
moves being played out one after another, though this test was not built to exclude it.

**Correction to A16.** It said the movers "broadcast" and that the per-move judgement could not come from where they look. That rested on averages. Case by case the looking does differ, and it is the larger part.

## Limits

- Giving T's square M's message creates a mix that square would not normally get, so the 48% and 58% are rough.
- What the square "already holds" that makes it react twice as strongly is not identified.
- The geometry of single heads is descriptive; the test that a few of them suffice failed.
- Twins share a from-square by construction. How moves by different pieces are told apart was not tested.

Code: `tools/per_move.py`, `tools/per_move_heads.py`; results `per_move_*.json`.
