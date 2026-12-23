# DIFF20: imagining the future inside the network (pilot design, written before any result)

Date: 2026-12-22. Status: implemented and checked on CPU (`IMPLEMENTATION.md`); launched 2026-12-22 on the
user's instruction to launch once the tests pass.

## Question

Our 9M model's weakness is consequences, not the board in front of it (`experiments/interp/A3_mistakes.md`):
it fails 17% of puzzles whose point is a consequence against 1% where the motif is visible; in 62% of its
puzzle failures the right move was its top choice at a middle layer and was then discarded; it finds the
opponent's refutation one move too late. Line refinement (predicting Stockfish's lines inside the network
and refining them over passes) was the 9M pilot's largest gain (+49 Elo at 20M positions), but extra passes
bought nothing (puzzles 81.3% at 2 passes, 82.8% at 3, 82.8% at 6).

Discrete diffusion over future moves ("Implicit Search via Discrete Diffusion", Ye et al., ICLR 2025,
arXiv:2502.19805) differs from our refinement in two ingredients that target that weakness:
1. **A world model:** it predicts the future boards, not only the moves.
2. **Diffusion training:** it learns to complete partly known futures at every noise level, so more
   inference steps can keep refining.

This pilot tests the two ingredients one at a time, on our 9M backbone, to learn which one matters.

## Arms (20M positions each, same recipe as the final 9M model)

Common: 13 layers × 256, 8 heads, relation bias `keys`, no GAB, WDL value head, KD 0.8 from T4, Muon +
AdamW, 20M positions from `data/lichess_l` shards 000–009 (the only shards with line data), seed 0, the
9M pilot's schedule. Lines: Stockfish's top 5 lines, first 3 moves each (the `lines` field).

| Arm | What it adds | Inference |
|---|---|---|
| **B0** (exists) | nothing: one pass | `n9_nogab`, 2367 Elo, no new cost |
| **R** refine | line refinement as in the 9M pilot (prelude 3 + core 6 × 3 passes + 4 more layers), no GAB | 3 passes (25 layer-runs) |
| **RW** refine + world model | R, plus every square token predicts its piece after 1, 2 and 3 plies of the main line, at every pass | 3 passes |
| **D** diffusion | the plain 13-layer network with the 15 line tokens; masked (absorbing-state) discrete diffusion over them | T denoising steps, T ∈ {1, 2, 4, 8} (13·T layer-runs) |
| **DW** diffusion + world model | D, plus the future-board predictions from RW | T ∈ {1, 2, 4, 8} |

Notes:
- R is re-run without GAB so every new arm matches the final recipe (the 9M pilot's refine arm had GAB).
- **World model.** Future boards come from applying the main line's moves to the current board
  (captures, castling, en passant and promotion included), computed on the fly in the training loop. They
  are predicted per square (13 classes) from the square tokens, as an auxiliary loss. No extra tokens, so
  the cost is small.
- **Diffusion.**
  - *Training:* sample a noise level t ~ U(0, 1]. Mask each line token with probability t, replacing it
    by a mask embedding plus its slot embedding; unmasked tokens show their true move as from + to
    embeddings. Cross-entropy on the masked tokens, weighted by 1/t as in masked diffusion
    (MDLM-style), plus the usual policy, value and KD losses on the board.
  - *Inference:* start fully masked. Each step predicts all masked tokens and unmasks the most confident
    ones on a fixed schedule; the unmasked moves are fed back.
  - *The move played:* the policy head on the square tokens after the last step (primary). The first move
    of the main line token is reported too.

## Measurements

For every arm and inference setting:
- **Elo, protocol v2:** Stockfish 19 at 1900/2200/2500, 50 ms per move, 150 openings × both colours, MLE
  with 95% interval (±~28).
- **Puzzles:** 10,000 Lichess puzzles, overall and split into consequence vs visible motifs with the
  theme split from `experiments/interp/A3_mistakes.md`.
- **Validation:** policy loss and agreement with Stockfish's best move on Lichess val.
- **Compute per move,** in layer-runs: B0 13, R/RW 25, D/DW 13·T. Wall-clock on CPU is reported too.
- **World-model accuracy** (RW, DW): per-square accuracy of the predicted boards at 1, 2 and 3 plies.

## Decision rules (fixed now)

Differences under ~40 Elo are within noise for one 900-game run; the thresholds follow the 9M pilot's.
1. **Diffusion vs refinement:** diffusion is better if the best of D/DW at T ≤ 2 (compute ≤ 26 layer-runs,
   about R's 25) is ≥ R + 25, or if D/DW at any T reaches ≥ R + 40.
2. **More steps pay:** the best diffusion arm at T = 8 ≥ the same arm at T = 2 + 25. This is the property
   our refinement lacked.
3. **World model helps:** RW ≥ R + 25, or DW ≥ D + 25 at the same T, **or** consequence-puzzle accuracy
   +2 points at equal or better Elo.
4. **Go / no-go for a full run:** the best arm ≥ B0 + 60 at ≤ 4× B0's compute per move (≤ 52 layer-runs).
   A full run needs line data for all 126 shards (a prep run of about $2 and about 125 GB more storage, about
   $3 a month) and about 3× the 9M run's training: roughly $60–70. That is inside the remaining budget only
   if nothing else is spent; the decision goes back to the user either way.
5. Search-based play (MCTS) is out of scope here; it can be added to the winner later.

## Cost (estimate; approval needed before launch)

| Item | Estimate |
|---|---|
| R and RW (about 2 h each on one L40S, refine-arm speed 2,980 pos/s) | ~$8 |
| D and DW (one pass per step in training: ~1.2× the plain run, about 50 min each) | ~$4 |
| Download of line shards to the boxes | ~$0 (same region) |
| Games: 2 + 8 settings × 900 games on a 32-vCPU box | ~$3 |
| **Total** | **~$15** |

Spent so far: $137 of $250. Two boxes in parallel (R+RW on one, D+DW on the other); 6 h cap each.

## Checks before launch (CPU)

1. The future-board computation matches python-chess on 1,000+ positions and lines, castling, en
   passant and promotion included.
2. All four new arms train, validate, save and reload; a few hundred steps on a small shard lower their
   losses.
3. Inference at T = 1, 2, 4, 8 plays legal moves through the engine and the game runner. At T = 1 with
   nothing unmasked, D reduces to a one-pass policy with masked tokens.
4. Old checkpoints (n9_full_ema, l1long_d14_ema, the refine pilot) load and play unchanged.
5. Throughput measured on CPU per arm, to correct the cost estimate.

## Amendment before launch (2026-12-22, no results seen)

- **Implementation choices** the design left open are in `IMPLEMENTATION.md` (world-model weight 1.0;
  stratified noise; linear unmasking schedule by confidence; D/DW validate at T = 2; the move played is the
  policy head after the last pass).
- **A known risk for rule 2.** In training, the true first move of a line is visible about half the time, so
  the policy head can learn to copy a filled-in first move. At play time that is the model's own earlier
  guess. In a 234K-parameter, 300-step toy model, more steps lowered accuracy (0.319 at T = 1 to 0.287 at T = 8).
  This says little about the 9M model, but it is recorded now, before any result.
- **Secondary setting, fixed now.** D and DW games are also played with `--no-commit-first` (inference only:
  first moves are never filled in, only the continuations) at T = 2, 4, 8. Decision rules 1–4 apply to the
  primary setting as written. The secondary setting is reported next to it, to tell "more steps don't help"
  from "the policy copies its own early guess". If only the secondary setting clears a rule, that is reported
  as such, and a training fix (never showing first moves) would be a new arm, not a re-reading of this one.

## Follow-up DS: the fixed recipe (2026-12-23, written before training; DIFF20 results known)

DIFF20 found the diffusion arms 74–91 Elo below one pass already at T = 1, consistent with the policy and value
being trained on passes that show true future moves. **DS** is D with one change, `--diff-clean-board`: each
training step runs two passes; the noisy pass (true moves partly shown) trains only the line tokens; policy and
value (the board's losses) train on a pass with every line token masked, the state play starts from. Same base,
data, seed and schedule as D. Toy check (4 × 64, 300 steps, CPU): D's policy accuracy falls from 30.3% at T = 1 to
25.4% at T = 2; DS holds 32.2% / 32.1%, and its puzzles stay at 25% for T = 1, 2, 4 against D's 20.7 → 17.3%.

Games (protocol v2): T = 1 with the policy head; T = 2, 4, 8 with the policy head and with the denoised main
line's first-move token (`--use-line`). References: B0 2367, R 2396, D best 2293.

Rules (fixed now):
1. **Diagnosis:** the leak explanation holds if DS at T = 1 is ≥ 2342 (within 25 of B0) and ≥ D's T = 1 + 40.
2. **Diffusion helps:** the best DS setting at T ≥ 2 is ≥ DS's T = 1 + 25.
3. **Diffusion vs refinement:** the best DS setting at T ≤ 2 is ≥ R + 25 (2421), or the best at any T is ≥ R + 40.
4. **Full run:** only if rule 3 holds and the best setting is ≥ B0 + 60 at ≤ 4× compute; the decision goes to the
   user either way. Cost of DS: one box, ~2.6× a plain step (two passes), about $4–5, plus games about $2–3.
