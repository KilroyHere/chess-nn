# phase1: architecture ablations at 2M positions

- **Status:** done (2026-12-08)
- **Card written:** retroactively (2026-12-09), from the report. There was no pre-registered rule.

## Question
Which cheap changes to the released Pawn architecture improve it at fixed size (about 1M params)?

## Setup
The first 2M positions of the Lichess eval dump, prepared on the box (`data/evals`, not kept). The
released Pawn schedule scaled to 2M positions. 2 seeds, one run at a time on one L4 (g6.2xlarge).

## Arms
| Arm | Change |
|---|---|
| base | released architecture (4 heads, GAB) |
| h8 | 8 attention heads |
| rel | + static 2D relative-position bias |
| legal | policy loss normalised over legal moves |
| relgab8 | relative bias + 8 GAB templates (instead of 16) |
| relonly | relative bias instead of GAB |
| mlp1 | MLP ratio 1x |

## Result
Puzzles: base 52.2 ± 0.2, h8 **53.8 ± 0.1**, rel 53.3 ± 0.4, legal 52.7 ± 0.3, relgab8 53.5 ± 1.4,
relonly 51.7 ± 0.7, mlp1 52.3 ± 0.6 (raw weights). GAB carries real weight: replacing it with a static
bias lost 0.6 points.

## Decision
Combine 8 heads + relative bias + legal mask as "best" and verify it in phase2.
