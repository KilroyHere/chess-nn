# lines: predict the best line, not only the best move

- **Status:** done (2026-12-09). Decision: adopt `heads2`; drop `ar2`/`ar3`. Confirmed in games:
  heads2 +83 Elo, ar2 +80 over base (card `lines_games.md`).
- **Card written:** after launch, before any result was seen (in-training reply accuracy only).

## Question
Does training the model to also predict the continuation of Stockfish's lines (our move, their
reply, our next move) teach it more about the position, and so improve the move it plays? Every
extra head and token is training-only: the play-time model is unchanged (973,161 params).

## Setup
Same positions as phase 2's 2M runs (byte-identical: `logs/data_compare.txt`), re-prepared with each
multi-PV line's first 4 moves (`data/lichess_l`). Best config, 2M positions, seeds 0 and 1, two runs at
a time on one L4 (g6.2xlarge), so pos/s is per run with a shared GPU. Code: commit 0f53ecd.

**As run** (differs from the plan above): the boxes hung after the first pair on a bare `wait` (fixed in
7f6701c), two ar runs together ran a 16 GB T4 out of memory (ar runs serial on small GPUs from 91f9bfc),
and one T4 spot box was reclaimed mid-run. Final hardware: base/heads2 seed 0 on an L4 and seed 1 on a T4,
two at a time; ar seed 0 on a T4 alone; ar seed 1 on an L4, two at a time. Hardware does not change the
math (same code, data, seeds, batch size), but it makes the registry's pos/s column meaningless across
arms. Speed comes from a separate check instead: each arm alone on one L4 for 600 steps
(`experiments/lines_speed.py`, logs in the batch's results.tgz, `logs/speed_*.txt`).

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
Puzzles (10,000 Lichess puzzles, raw weights; EMA agrees), validation on the Lichess eval val set:

| Arm | Puzzles s0 / s1 | Gain vs base s0 / s1 | Mean gain | 1600+ bands s0 / s1 | Val acc | Val pol | Reply acc | Train speed (same L4) |
|---|---|---|---|---|---|---|---|---|
| lines_base | 54.9 / 55.9 | | | 24.7 / 25.5 | 46.5 | 1.746 | | 11,860 pos/s |
| **lines_heads2** | 58.6 / 59.0 | +3.7 / +3.0 | **+3.4** | 27.6 / 28.1 | 47.8 | 1.708 | 31.0 | 11,260 (−5%) |
| lines_ar2 | 58.5 / 57.7 | +3.6 / +1.8 | +2.7 | 28.1 / 27.4 | 47.8 | 1.703 | 38.9 | 6,830 (−42%) |
| lines_ar3 | 57.8 / 57.3 | +2.9 / +1.4 | +2.1 | 27.4 / 27.2 | 47.8 | 1.704 | 38.4 | 6,390 (−46%) |

By rating band (mean of seeds, points vs base): heads2 +2.9 (400–799), +3.0 (800–1199), +4.8 (1200–1599),
+4.0 (1600–1999), +1.5 (2000–2399), +1.7 (2400–2799). ar2 matches it from 1200 to 2399 but gains only
about half as much below 1200.

- Every line arm improves the move itself, not just the extra outputs: validation policy loss falls
  from 1.746 to about 1.705 and move accuracy rises 1.3 points, with the play-time model unchanged
  (973,161 params).
- ar predicts the reply better (39% vs 31%) but does not turn that into a better move than heads2.
- The seed spread of the baseline is 1.0 point, so the heads2 gain (+3.0 and +3.7) is well outside noise.

## Decision
- **Adopt `--line-mode heads --line-len 2`** for the next long run: +3.4 points with both seeds positive
  (rule: 0.7), +2.8 in the 1600+ bands, 5% slower to train (rule: 25%), no play cost.
- **Drop ar2 and ar3.** They pass the puzzle bar but train 42-46% slower (over the 25% limit) and are
  0.7-1.3 points behind heads2 (rule: prefer heads unless ar is 0.5+ points better).
- Caveat: 2M positions is a short run. Auxiliary targets often help most when data is scarce, so the
  gain may shrink at 180M; the next long run should keep a no-lines control or compare against p4_full.
- ray1 uses `lines_base` as its control; with this result ray arms could also be stacked on heads2 later.
