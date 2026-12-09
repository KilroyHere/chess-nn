# phase6r1: DAgger round 1 (on-policy relabelling)

- **Status:** done (2026-12-09)
- **Card written:** retroactively (2026-12-09), from the report.

## Question
The model matches Stockfish's best move 54% of the time on Lichess positions but 47% on its own
games. Does fine-tuning on its own positions, relabelled by Stockfish, close that gap and gain Elo?

## Setup
Start from `phase4.p4_full@ema`. 2M positions from the model's games (self-play and vs Stockfish
1600-2500), relabelled by Stockfish 19 MultiPV-5 at 75K nodes on CPU spot boxes. 8M-position fine-tunes
(7,812 steps) at a quarter of the phase 4 learning rate.

## Arms
| Arm | Data |
|---|---|
| p6_r1_dagger | relabelled own positions + fresh Lichess, 50/50 |
| p6_r1_control | fresh Lichess only, same steps |

## Result
Elo 2137 for both (vs 2132 at start); puzzles 76.4 vs 76.1. Within noise.

## Decision
Run round 2 and add a Stockfish self-play arm (phase6r2).
