# lines: predict the best line, not only the best move

- **Status:** running (launched 2026-12-09)
- **Card written:** after launch, before any result was seen (in-training reply accuracy only).

## Question
Does training the model to also predict the continuation of Stockfish's lines (our move, their
reply, our next move) teach it more about the position, and so improve the move it plays? Every
extra head and token is training-only: the play-time model is unchanged (973,161 params).

## Setup
Same positions as phase 2's 2M runs (byte-identical: `logs/data_compare.txt`), re-prepared with each
multi-PV line's first 4 moves (`data/lichess_l`). Best config, 2M positions, seeds 0 and 1, two runs at
a time on one L4 (g6.2xlarge), so pos/s is per run with a shared GPU. Code: commit 0f53ecd.

## Arms
| Arm | Flags | Trains on |
|---|---|---|
| lines_base | best config | move only (baseline for this batch and for ray1) |
| lines_heads2 | `--line-mode heads --line-len 2` | extra from/to heads for moves 2-3 of PV1 |
| lines_ar2 | `--line-mode ar --line-len 2 --line-pvs 5` | move tokens appended, causal per line, all PVs |
| lines_ar3 | `--line-mode ar --line-len 3 --line-pvs 5` | as ar2, one move longer |

## Decision rule
- **Adopt** a line arm for the next long run if it gains at least 0.7 puzzle points over lines_base
  with both seeds positive, or at least 1.5 points in the 1600+ bands combined with no overall loss.
- Training slowdown up to 25% is acceptable (play cost is zero).
- Gains below 0.5 points, or seeds that disagree, are noise at 2 seeds: drop the arm.
- ar vs heads: prefer heads unless ar beats it by 0.5+ points (simpler, cheaper).

## Result
(pending)

## Decision
(pending)
