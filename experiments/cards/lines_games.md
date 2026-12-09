# lines_games: do the best-line gains show up in games?

- **Status:** running (launched 2026-12-09)
- **Cost:** one GPU box (for its CPUs), about 1-2 hours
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
(pending)

## Decision
(pending)
