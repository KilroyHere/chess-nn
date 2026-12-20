# N9: a separate ~9M-parameter model

A second model, next to the < 1M final (`weights/l1long_d14_ema`, 2347 one-pass), sized to DeepMind's
searchless 9M (8,954,240 params; 2474 on our protocol v2, ~35 forward passes per move). Questions:

1. Does our one-pass recipe at 9M match or beat DeepMind's 9M at 1/35 of its inference compute?
2. The clean capacity test the 1M work lacked: same recipe and data at 1M, 4M (T4, 2422) and 9M.

Spend is tracked with `infra/aws/cost.py` like the $150 goal (experiment names `n9_*`), against what is
left of that budget: $48.90 when N9 started.

Protocol: v2 (`experiments/goal150/LEDGER.md`), unchanged.

## P0. Pilot (pre-registered 2026-12-20, before any result)

**Purpose.** Choose the full run's configuration at 1/13 of a pass (20M positions per arm, ~$1–2 an arm)
instead of on a ~$20-per-pass full run. A pilot ranks options. It does not predict the final Elo:
20M positions is ~2 positions per parameter, so every arm is far from converged.

**Common to every arm:** Lichess shards `lichess_l/train_000–009` (20.2M positions, one pass; the same
positions as `lichess/` plus multi-PV lines), T4's precomputed policy mixed into the target
(`lichess_t`), Muon 0.02 + AdamW 0.003, warmup 500, last 25% decayed, EMA 0.998, batch 1024, seed 0,
relation bias `keys`, and the new **win/draw/loss value head** (`--wdl`).

| Arm | Shape | Params | Question |
|---|---|---|---|
| `n9_w256` | 13 layers × 256, GAB, KD 0.8 | 8,894,451 | the reference arm |
| `n9_d18` | 18 × 216, GAB, KD 0.8 | 8,844,431 | is deeper better at 9M (as at 1M)? |
| `n9_kd3` | 13 × 256, GAB, KD 0.3 | 8,894,451 | does a 4M teacher hold a 9M student back? |
| `n9_nogab` | 13 × 256, no GAB, KD 0.8 | 8,661,747 | is GAB worth its ~2% of parameters at 9M? |
| `n9_refine` | 13 × 256 as 3 + 6×3 shared + 4, refining 5 lines × 3 moves, KD 0.8 | 8,956,243 (+2K over DeepMind's) | does line refinement (+57 at 1M) hold at 9M? |

Box a runs the first four in sequence; box b runs `n9_refine` (≈ 3× the compute per position). Then
one CPU box plays protocol-v2 one-pass games for all five (900 each).

**WDL head.** Our positions carry engine evals, not game results, so the targets are derived: the
expected score W + D/2 stays exactly the stored value (Lichess's curve, the scale every earlier model and
the MCTS settings use), and only the draw share comes from Stockfish's win-rate model (eval + material),
capped where the value leaves no room. It is a fixed function of eval and material, so it teaches the
network nothing it could not compute from the value. Expected effect on play: about zero. It is
included so the full model has the head from the start, and is not separately tested (no scalar
control).

**Decision rules (one seed: each 900-game comparison resolves about ±25–28 Elo):**
- **Shape:** 18 × 216 only if ≥ `n9_w256` + 25; otherwise 13 × 256 (faster).
- **KD weight:** 0.3 if `n9_kd3` ≥ `n9_w256` − 10. Short runs flatter distillation, so a tie favours
  less teacher. Otherwise 0.8.
- **GAB:** dropped only if `n9_nogab` ≥ `n9_w256` in games *and* in Lichess val policy loss.
- **Refinement:** adopted only if ≥ `n9_w256` + 40. It costs about 3× the training per position, so a
  full run with it is about 3× the price.
- **Go/no-go for the full run:** the best arm should beat the 1M recipe at the same 20M positions
  (P4's `d14k8`, 2233) by ≥ 40. Below that, the extra capacity is not showing at this data size. A full
  run could still pay at scale, but the decision then goes back to the user.

**Checks before launch (CPU, tiny shard):** all five configurations train, validate, solve puzzles, save
and reload; WDL and refine checkpoints play through `pt.engine` and `pt.mcts`; old checkpoints load
unchanged (`wdl` defaults to off). The WDL target keeps W + D/2 equal to the stored value to float
precision.

**Stopping conditions:** each box has a 6 h cap. If `n9_w256` trains below 3,000 positions/s, a 2-pass
full run would cost > $55: the full run is cut to 1 pass or reconsidered before launch.

**Estimated cost:** box a ~4.5 h (~$8), box b ~3 h (~$5), games ~$1.5: about $15. That leaves about $34,
enough for a 1-pass full run (~$20) plus its games, not 2 passes.

**Addendum (07:20 UTC, pilot running, no result seen yet).** Two practical limits on the refinement
rule:
- **Data.** Line data exists only for shards 000–009 (20M positions). A full refine run would need lines
  for the other 234M positions: a re-run of `prep.py` over the Lichess dump. Its cost is not in the
  budget estimate.
- **Price.** At the measured 2,600 positions/s (0.35× the reference arm's 7,400), one pass is ~27 h,
  ~$46. That is more than the ~$34 left after the pilot.

So even if refinement clears +40, the full run uses the best non-refine arm and refinement is reported
as a result for a later run. The other rules stand.

**Measured speed:** `n9_w256` 7,400 positions/s on the L40S, so one full pass (254M) ≈ 9.5 h ≈ $16.

## Pilot results (20M positions each, 2026-12-20)

Protocol v2 (900 games each vs Stockfish 1900/2200/2500, 50 ms). Val = EMA weights on Lichess val
(policy cross-entropy vs Stockfish, lower is better). Puzzles = EMA, 10,000 Lichess puzzles. Speed = L40S.

| Arm | Params | Elo (95% CI) | Δ vs w256 | Val policy | Val value | Puzzles | Positions/s |
|---|---|---|---|---|---|---|---|
| `n9_w256` (13×256, KD 0.8) | 8,894,451 | 2357 (2329–2385) | — | 1.3705 | 0.5169 | 82.0% | 8,174 |
| `n9_d18` (18×216) | 8,844,431 | 2381 (2353–2410) | +24 | 1.3665 | 0.5166 | 82.0% | 6,311 |
| `n9_kd3` (KD 0.3) | 8,894,451 | 2314 (2286–2341) | −43 | 1.3889 | 0.5186 | 80.3% | 8,417 |
| `n9_nogab` (no GAB) | 8,661,747 | 2367 (2339–2395) | +10 | 1.3701 | 0.5170 | 81.7% | 8,839 |
| `n9_refine` (3+6×3, refine) | 8,956,243 | 2406 (2378–2435) | +49 | 1.3537 | 0.5163 | 82.8% | 2,980 |

**Rules applied as written:**
- **Shape:** d18 is +24, the rule needs +25 → **13×256 stays.** A near miss: d18 also has the
  better val policy loss. It is 23% slower to train, so a deep full run would get fewer positions for the
  money. Its gain is within noise of the threshold, not a sign that depth fails.
- **KD:** kd3 is −43, the rule needs ≥ −10 → **KD 0.8 stays.** The teacher mix helps at 9M as at 1M.
- **GAB:** nogab is ≥ w256 in games (+10) *and* in val policy (1.3701 vs 1.3705) → **GAB is dropped.**
  Both margins are inside noise; the rule was "drop unless it earns its keep", and it did not. Dropping
  it also makes training 8% faster.
- **Refinement:** +49 clears +40, the largest gain of the pilot, but per the 07:20 addendum a full
  refine run is out of budget and out of data → **reported as a result for a later run.**
- **Go/no-go:** best non-refine arm 2381 (d18) / 2367 (the chosen recipe's closest arm, nogab) vs the
  1M `d14k8` at 20M + 40 = 2273 → **go.** At 20M positions the 9M arms are already ~+100 over the 1M.

**Pilot cost:** $10.44 (two L40S boxes $9.70, three games boxes $0.75; one games box failed at once
because the models were uploaded to the wrong S3 prefix, $0.05). Spent overall $111.54, $38.46 left.

## Full run (N9F) — settings fixed before launch

`n9_full`: 13×256, 8 heads, keys relation bias, **no GAB**, WDL value head, KD 0.8 from T4, all 126
Lichess shards (254M positions). **381M positions = 1.5 passes.** At the nogab arm's 8,800 positions/s
this is ~12 h, ~$21 on spot L40S. That leaves ~$17 for evaluation (~$4) and margin for a spot
interruption. Two passes (~$29) would leave too little margin; one pass (~$14) would leave money unused
on a model that, unlike the 1M one, is not parameter-bound at 20M (train and val loss still falling
together).

**Evaluation planned:** v2 one-pass games; final-eval template (top-5 lookahead, matches vs DeepMind
9M); MCTS 128 simulations if the budget allows. Reference points on v2: DeepMind 9M 2474, T4 (4M) 2422,
our 1M `l1long_d14_ema` 2347.
