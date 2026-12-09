# phase2: combine the winners and verify at 10x data

- **Status:** done (2026-12-08)
- **Card written:** retroactively (2026-12-09), from the report.

## Question
Do the phase 1 winners stack, and does the gain survive at 20M positions?

## Setup
Lichess shards `data/lichess/train_000.npz` (2M) and `train_00[0-9]` (20M). g6.xlarge, one run at a time.
The 2M baseline's three seeds are phase1 `base_s0`, `base_s1` (on `data/evals`) and phase2 `p2_base_s2`
(on `data/lichess`, later shown to be the same positions as the lines batch's data).

## Arms
| Arm | Config | Positions | Seeds |
|---|---|---|---|
| p2_best | `--heads 8 --rel-bias --legal-mask` | 2M | 3 |
| p2_base | baseline | 2M | 1 (+2 from phase1) |
| p2_best20 / p2_base20 | as above | 20M | 1 |

## Result
2M: best 54.7 ± 0.6 vs baseline 52.6 ± 0.5. 20M: best 71.2 vs 69.5. The gain holds at 10x data.
8 heads (head size 12) trained 2x slower; padding heads to 16 (`--pad-heads`) restored the speed
with identical outputs.

## Decision
"Best" config (973K params) becomes the default for every later batch.
