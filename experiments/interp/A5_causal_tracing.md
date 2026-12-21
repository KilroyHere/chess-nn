# A5. Causal tracing on minimal pairs

**Question.** When one piece decides the move, where in the network (which layer, which square) does that
information live?

**Answer.** It starts on the edited square and is gone from there by the middle of the network. For a few
layers it is spread over other squares. Then it collects on the **to-square of the chosen move**, which by
the last layer carries 61% (median) of the decision. The from-square carries almost none (≤ 2%). The told
relation input is necessary early but not sufficient: computed from the clean board with everything else
edited, it restores 5% (median).

Code: `tools/causal_trace.py`; results `trace_n9.json`; pairs `trace_n9_pairs.jsonl` (reusable in Phase B).

## Pairs

From DeepMind's puzzles (position after the opponent's setup move) whose first move the 9M model finds, we
remove one non-king piece (either colour, not the moving piece). The board must stay legal, the model's move
M must stay legal, and the model must now play a different move M'. Per puzzle we keep the edit that lowers
M's logit most.

- **400 pairs** from 7,815 puzzles scanned (233 in the puzzle `dev` split, 167 in `test`).
- **Edits.** Removed pieces: 223 of the side to move, 177 of the opponent. By type: P 63, R 57, p 51, r 44,
  b 37, B 33, q 33, N 32, Q 28, n 22.
- **Stockfish agrees the position changed.** It also leaves M on the edited board (depth 10) in 90% of
  pairs, so these are mostly chess-meaningful edits, not quirks of the network.
- **Size of the swing.** Logit difference M − M': +5.3 on the clean board, −5.5 on the edited one (means).

## Method

Corrupted run on the edited board; restore the clean run's residual stream on a group of squares at one
point (the embedding, or after layer *l*); measure recovery = (LD_patched − LD_edited) / (LD_clean − LD_edited),
where LD = logit(M) − logit(M'). The relation input of the corrupted run is computed from the edited board
unless stated, so restoring the residual cannot restore what the told relations say. Square groups are
disjoint, assigned in priority order: edited square, M's from-square, M's to-square, M''s from-square,
M''s to-square, all others.

## Results (median recovery; mean in `trace_n9.json`)

| Restored after → | emb | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 | L11 | L12 | L13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| edited square | 0.36 | 0.30 | 0.27 | 0.14 | 0.12 | 0.10 | 0.05 | 0.04 | 0.03 | 0.03 | 0.02 | 0.01 | 0.01 | 0.00 |
| edited square + clean relations | 1.00 | 0.89 | 0.72 | 0.54 | 0.47 | 0.40 | 0.33 | 0.24 | 0.21 | 0.17 | 0.14 | 0.13 | 0.11 | 0.08 |
| M from-square | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.02 | 0.02 |
| **M to-square** | 0.00 | 0.00 | 0.01 | 0.01 | 0.03 | 0.04 | 0.07 | 0.11 | 0.22 | 0.30 | 0.40 | 0.51 | 0.56 | **0.61** |
| M' from-square | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| M' to-square | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.01 | 0.02 | 0.03 | 0.04 | 0.06 | 0.10 | 0.22 |
| all other squares (mean) | 0.00 | 0.00 | 0.03 | 0.07 | 0.12 | 0.15 | 0.16 | 0.17 | 0.17 | 0.14 | 0.11 | 0.08 | 0.05 | 0.00 |
| all squares | 0.36 | 0.57 | 0.81 | 0.83 | 0.92 | 0.93 | 0.94 | 0.97 | 0.97 | 0.98 | 0.99 | 1.00 | 1.00 | 1.00 |
| clean relations only (no residual restored) | 0.05 | | | | | | | | | | | | | |

(The "all other squares" row is the mean; its median is 0 at most stages because the effect is spread over
many squares in a minority of pairs.)

## Reading

1. **The told relations matter early, not alone.** Restoring every square's residual at the embedding
   recovers only 36%, because the relation input still describes the edited board. By layer 2 the residual
   carries 81% of the decision without help from the relations. Conversely, clean relations alone give 5%.
   The told relations are an input the network processes over the first few layers, not a shortcut to the
   answer.
2. **The decision leaves the edited square fast.** With clean relations, the edited square alone
   restores 89% after layer 1, about half after layer 4, and 8% at the end.
3. **The decision is written where the piece goes, not where it comes from.** The to-square of the chosen
   move rises steadily from layer 6 to 0.61 at the end. The from-square stays at or below 0.02 throughout,
   for M and M' alike. The policy head scores a move as from-vector · to-vector (`pt/model.py`). These
   results say the comparison between M and M' is settled mostly in the to-square's vector. This fits A1:
   the to-square of Stockfish's move is readable from several late heads' outputs (L11.5 AUC 0.93), the
   from-square from none beyond what the board gives.
4. **A middle phase uses other squares.** Between layers 4 and 10, restoring "all other squares" recovers up
   to 17% on average: the information passes through squares that are neither the edited one nor the move's.

## Caveats

- Pairs are selected so that the model's move flips, from puzzles the model solves; they over-represent
  sharp tactical positions.
- Removal edits only (no added or moved pieces). Removing a piece also changes material, so part of each
  effect may run through "material changed", not the specific tactic.
- Recovery ratios can exceed [0, 1] in single pairs. Medians are the headline; means are in the JSON.
- Patching the residual at a square also changes the keys, queries and values other squares compute from it
  downstream. "Where the information is" means "which square's residual, if clean, carries it forward", not
  where it is used.
