# phase6r2: DAgger round 2 + Stockfish self-play arm

- **Status:** done (2026-12-09)
- **Card written:** retroactively (2026-12-09), from the report.

## Question
Does a second round compound the DAgger gain? Is the model's own distribution what matters, or would
any Stockfish-labelled positions do?

## Setup
Round-2 arms start from their round-1 models (`p6_r1_dagger@ema`, `p6_r1_control@raw`). The new 2M
positions come from `p6_r1_dagger`'s own games. The SF arm starts from `phase4.p4_full@ema` with 2M
positions from Stockfish self-play, labelled the same way. 8M positions each. Every phase 6 model was
re-matched here (600 games each) and cross-evaluated on all validation sets (evals.jsonl).

## Arms
| Arm | Parent | Data |
|---|---|---|
| p6_r2_dagger | p6_r1_dagger | round-1 + round-2 relabelled positions + Lichess |
| p6_r2_control | p6_r1_control | Lichess only |
| p6_sf | p4_full | Stockfish self-play positions + Lichess |

## Result
Elo: r2_dagger **2159**, sf 2145, r2_control 2132 (±15-20). Puzzles 76.2 / 75.2 / 75.5.
Relabelling cuts policy loss against Stockfish by 0.1-0.2 nats on every Stockfish-labelled set
(ChessBench 2.421 → 2.216); the control barely moves. Own positions beat Stockfish's everywhere except
on the SF arm's own positions.

## Decision
`p6_r2_dagger` (EMA) released as `pawn-dagger`. Gain is about one standard error: suggestive, not
proven. Next: more and larger rounds mixed into a longer main run.
