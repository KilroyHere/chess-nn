# phase3: better training targets (action-value head, ChessBench)

- **Status:** done (2026-12-08; p3_avmix40 finished on the phase 6 round-1 box after a spot reclaim)
- **Card written:** retroactively (2026-12-09), from the report.

## Question
Does a per-move action-value (q) head, or DeepMind's ChessBench action values, give a better policy?

## Setup
20M positions (40M for the mix), best config, seed 0, g6.2xlarge. Val on Lichess and ChessBench test.

## Arms
| Arm | Data | Target |
|---|---|---|
| p3_q20 | Lichess | policy + value + q head (`--q-weight 1`) |
| p3_avonly20 | ChessBench action values only | q head only (play by argmax q) |
| p3_avmix40 | Lichess + ChessBench, about 50/50 | policy + value + q |

## Result
q20: policy 71.2 (same as best), q-head play 70.1. avonly20: policy 10.9 (no policy target), q-play
50.4. avmix40: policy 71.1, q-play **71.8**. ChessBench bags hold about one (position, move) pair per
position, so they can supervise only the q head.

## Decision
No policy gain, so phase 4 kept the plain best config. The q head is a possible play-time option.
