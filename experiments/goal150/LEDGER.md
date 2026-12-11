# $150 goal: strongest searchless model under 1M parameters

Goal set 2026-12-11: maximise playing Elo against Stockfish with a model strictly under 1,000,000
parameters, for at most $150 of new compute (training, data, evaluation, storage, failed runs). The
model plays as before: one forward pass per move, no search; the only play-time logic is the existing
repetition filter.

Starting point: **keys180** (980,841 parameters, 77.9% puzzles, 2211 Elo on protocol v1).

## Budget

Tracked by `infra/aws/cost.py` (every box: runtime x mean spot price in its zone, plus EBS; files in
`experiments/budget/`). Spend before this goal (about $35–43) is not counted here.

| Date | Item | Cost | Cumulative |
|---|---|---|---|
| (filled as boxes finish) | | | |

## Evaluation protocol v2

Fixed for every model from here on, so Elo differences are paired comparisons:

- **Opponent:** Stockfish 19, `UCI_LimitStrength` at UCI_Elo 1900, 2200 and 2500, 1 thread, 16 MB hash,
  50 ms per move, on a c7i/c7a 8xlarge CPU box (32 vCPUs; one Stockfish per game, pool sized to the
  cores so Stockfish always gets its full time).
- **Openings:** 150 positions sampled once (seed 2026) from Stockfish's `8moves_v3` book
  (`pt/openings_v2.epd`); each is played twice, once with each colour: 300 games per level, 900 per
  model.
- **Model:** argmax of the policy from move 1 (the book provides the variety), with the repetition
  filter as in v1. One forward pass per move, CPU inference.
- **Elo:** maximum likelihood over the three levels on the UCI_Elo scale, with a 95% interval from the
  likelihood profile. A claimed gain needs to clear the noise of a paired comparison (about ±25 Elo at
  95% for 900 games each).

Protocol v1 (no book, 8 sampled opening plies, 1600/1900/2200, 600 games) numbers are kept for history
but not mixed with v2.

## Experiments

(One entry per experiment: hypothesis, config, parameters, cost, result, conclusion, next.)

### G0. Audit and diagnosis (2026-12-11, $0: run in the session container)

- **Assets:** 254M labelled Lichess positions (shards `train_000`–`125`; keys180 used 182M), 6M
  Stockfish-labelled positions from the earlier DAgger rounds (`data/dagger/r1_*`, `r2_*`, `sf_*`), all
  checkpoints of the 20M and 180M runs, the training and game pipelines.
- **Prices now:** g6e.xlarge (L40S) spot $1.68–1.84/h, g6.xlarge (L4) $0.67–0.76/h, c7i.8xlarge
  $0.57–0.86/h. keys180 trains at 24.4K positions/s on an L40S, so 100M positions cost about $2.1.
  Spot GPU quota: 8 vCPUs (two g6e.xlarge at once).
- **Diagnosis** (`tools/diagnose.py`: 100 games of keys180 vs Stockfish 2200, every model move reviewed
  by Stockfish at depth 14): +34 =49 −17.
  - The model reaches a winning position (≥75% win chance) in 32 of its 49 draws and 9 of its 17
    losses, then gives it back.
  - Win chance lost per game: middlegame 74 points, endgame 25, opening 17. 7.6% of middlegame moves
    are mistakes (≥10 points), against 3.1% in the opening and 2.6% in endgames.
  - 77% of mistakes miss a quiet best move; only 23% miss a capture, check or promotion.
  - Repetition draws are not lost wins: in 26 of 40 the model was worse than −1.5 pawns at the end
    (limited-strength Stockfish let it off). No play-time fix there.
- **Conclusion:** the limit is general middlegame move quality, not a specific bug. Levers: capacity
  used better (depth), more training, the model's own positions (DAgger), richer targets
  (distillation). Policy-target temperature is ruled out: 57% of positions have a single labelled
  move, and multi-PV targets are already soft (median top-move mass 0.5).
- **Parameter budget:** GAB costs 170K of keys180's 981K parameters; the ray relations already supply
  exact board geometry, so the GAB parameters may be better spent on depth.
