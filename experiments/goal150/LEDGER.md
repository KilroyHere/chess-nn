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
