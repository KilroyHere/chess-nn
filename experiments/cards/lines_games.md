# lines_games: do the best-line gains show up in games?

- **Status:** done (2026-12-09). Both line arms confirmed in play (+80 Elo); heads2 stays the choice.
- **Cost:** one c7i.8xlarge spot box (32 vCPUs, no GPU: none was available), about 30 min of play
- **Card written:** before launch, after the puzzle results (`lines.md`)

## Question
The lines batch was judged on puzzles and validation only. `heads2` gained +3.4 puzzle points and
was adopted; `ar2` gained +2.7, matched `heads2` on validation and was dropped for training 42% slower.
But puzzles do not always track play: in Phase 6 the self-play arm lost 1.2 puzzle points and kept
its Elo. And `ar2` predicts the opponent's reply much better (39% vs 31%), which may matter more in
games than in puzzles. So: do the gains hold in games, and does `ar2` play better than its puzzle
score suggests? No 2M-position model has an Elo yet, so the baseline plays too.

## Setup
EMA weights of the six runs `lines.lines_{base,heads2,ar2}_s{0,1}` (registry). `pt.play`, Stockfish 19
with UCI_LimitStrength at 1320, 1600 and 1900, 200 games per level (600 per model), 50 ms/move,
`--avoid-repetition`, first 8 plies sampled at temperature 0.5 for variety. Same harness as the
Phase 4/6 matches except the levels: 2200 is replaced by 1320 because 2M-position models are far
weaker. Elo is the maximum-likelihood fit over the three levels (Stockfish's UCI_Elo scale).
Commands: `infra/aws/batches/lines_games_cmds.sh`.

Noise: about ±15-20 Elo per model (1 SD), about ±12 per arm (mean of 2 seeds), so about ±17 for the
difference between two arms. Seed-to-seed differences are part of the noise too.

## Decision rule
- **Confirmed in play:** an arm beats base by 35+ Elo on the mean of seeds (about 2 SD) with both
  seeds above the base mean.
- **Not shown:** a difference under 20 Elo, or seeds that disagree. That is not evidence against the
  puzzle gain, only that games at this size can't confirm it.
- **ar2 vs heads2:** reinstate `ar2` if it beats `heads2` by 35+ Elo; then its 42% training cost
  buys real strength. Otherwise `heads2` stays the choice.

## What would justify training on more positions
2M positions is about 1% of the Phase 4 run (180M, 2132 Elo, 76.4% puzzles), and extra training
targets often help most when data is scarce, so the gain could shrink with more data.
- **If an arm is confirmed in play:** a 20M-position check (base vs that arm, 1 seed each, about
  30-50 min each on one L4) to see whether the gain holds at 10x data. If it does, a 180M run of the
  arm, compared against `phase4.p4_full` (same config and data without lines, already matched at 2132).
- **If both line arms are confirmed and ar2 beats heads2:** include `ar2` in the 20M check.
- **If nothing is confirmed in play:** still worth the 20M check only if puzzles and validation keep
  the gain there; the puzzle gain alone is large (+3.4, about 3x the baseline's seed spread).
- Cost note: line data exists only for the first 2.1M positions. 20M needs about 10x that prep
  (a CPU box, under an hour); 180M needs the whole Lichess eval file re-prepared with lines.

## Result
Matches rows `lines_games` in `experiments/matches.jsonl` (EMA weights; W-D-L per level, Elo fit):

| Arm | SF 1320 (s0 / s1) | SF 1600 | SF 1900 | Elo s0 / s1 | Mean Elo | vs base |
|---|---|---|---|---|---|---|
| lines_base | 0.760 / 0.792 | 0.385 / 0.412 | 0.273 / 0.253 | 1577 / 1591 | 1584 | |
| **lines_heads2** | 0.810 / 0.880 | 0.485 / 0.525 | 0.333 / 0.335 | 1648 / 1686 | **1667** | **+83** |
| lines_ar2 | 0.887 / 0.858 | 0.458 / 0.510 | 0.318 / 0.315 | 1660 / 1667 | 1664 | +80 |

(Scores per level are wins plus half the draws, 200 games each.)

- Both line arms beat base by about 80 Elo, more than 4 SD of the arm difference (about ±17), and
  every line-arm seed (1648-1686) is above both base seeds (1577, 1591).
- The gain shows at every level (heads2 scores +0.07 at 1320, +0.11 at 1600, +0.07 at 1900). Against
  the weakest opponent the line models lose about half as many games (14-27 losses vs 31-40).
- ar2 and heads2 are tied (1664 vs 1667). ar2's better reply prediction (39% vs 31%) does not show up
  in games either.
- Absolute numbers are on Stockfish's UCI_Elo scale at 50 ms/move. They are comparable with each
  other and with the Phase 4/6 matches (same harness), but the 2M models' performance by level is
  uneven (higher against 1900 than 1600 for every model), so read the arm differences, not the
  absolute level.

## Decision
- **The puzzle result holds in play:** heads2 (+3.4 puzzle points) is about +83 Elo at 2M positions.
  heads2 stays adopted.
- **ar2 stays dropped:** equal in games, 42% slower to train (rule: reinstate only at +35 Elo over heads2).
- **Next: the 20M-position check** (base vs heads2, 1 seed each) from the section above, to see
  whether the gain holds with 10x data before a 180M run against `phase4.p4_full`. Needs lines prep
  for the first 20M positions first.
