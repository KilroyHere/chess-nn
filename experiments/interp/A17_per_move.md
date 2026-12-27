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
