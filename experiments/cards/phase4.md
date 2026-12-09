# phase4: full 180M-position run of the best config

- **Status:** done (2026-12-08)
- **Card written:** retroactively (2026-12-09), from the report.

## Question
Does the best config beat the released model at the released model's data and schedule?

## Setup
180M positions from `data/lichess/train_0[0-8][0-9].npz`, best config + `--pad-heads`, the released
schedule, g6.2xlarge spot with resumable checkpoints.

## Result
Puzzles 76.4% (EMA) vs released 74.6%. Elo 2132 vs released 2096 on the same harness (600 games each
vs Stockfish 19 at 1600/1900/2200). Released model, re-measured: 0.840 / 0.688 / 0.527 (not in
matches.jsonl: its per-level W-D-L wasn't kept).

## Decision
Released as `pawn-p4` (EMA weights, run `phase4.p4_full`). Starting point for phase 6.
