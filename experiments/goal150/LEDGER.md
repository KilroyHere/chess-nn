# $150 goal: strongest searchless model under 1M parameters

Goal set 2026-12-11: maximise playing Elo against Stockfish with a model strictly under 1,000,000
parameters, for at most $150 of new compute (training, data, evaluation, storage, failed runs). The
model plays as before: one forward pass per move, no search; the only play-time logic is the existing
repetition filter.

Starting point: **keys180** (980,841 parameters, 77.9% puzzles, 2211 Elo on protocol v1).

## Budget

Tracked by `infra/aws/cost.py` (every box: runtime x mean spot price in its zone, plus EBS; files in
`experiments/budget/`). Spend before this goal (about $35–43) is not counted here.

Spend by experiment (2026-12-11 14:00 UTC; `python infra/aws/cost.py report` gives the live numbers):

| Experiment | What | Cost | Cumulative |
|---|---|---|---|
| G0b | v2 baselines (4 models × 900 games) | $0.38 | $0.38 |
| P1 | 20M pilot: deep10 / deep14 / kd20, 2 seeds, + games | $4.08 | $4.46 |
| D1 | DAgger data: 3.05M Stockfish-labelled positions from keys180's games | $2.29 | $6.75 |
| T4 | 4M-param teacher, 254M positions, games, 126-shard labelling | $15.50 | $22.25 |
| P2 | deep10 + KD 0.5 / 0.8, + games | $2.86 | $25.11 |
| P3 | data reuse (10M × 2) | $1.35 | $26.46 |
| P4 | deep14 + KD 0.8, KD 1.0 (incl. one spot interruption), + games | $3.55 | $30.01 |
| P5 | deep18 (no games) | $1.75 | $31.76 |
| P6 | T4 as the 20M teacher, + games | $2.28 | $34.04 |
| P7 | on-policy distillation fine-tune, + games | $2.55 | $36.59 |
| L1, L1-long | long student runs (running) | ~$55 projected | ~$92 |

Reserved: final validation games (~$2), S3 storage (~$3/month for ~140 GB), spot-interruption slack.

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

### G0b. Protocol v2 baselines (2026-12-11, $0.38: one c7i.8xlarge spot box)

| Model | Params | SF 1900 | SF 2200 | SF 2500 | v2 Elo (95% CI) | v1 Elo |
|---|---|---|---|---|---|---|
| ray180.keys180 | 980,841 | 0.732 | 0.560 | 0.438 | **2279** (2252–2307) | 2211 |
| phase4.p4_full | 973,161 | 0.643 | 0.522 | 0.388 | 2218 (2191–2245) | 2118 |
| ray20.ray_keys_s0 (20M) | 980,841 | 0.580 | 0.402 | 0.322 | 2132 (2105–2160) | 2032 |
| ray20.ray_keys_s1 (20M) | 980,841 | 0.582 | 0.412 | 0.298 | 2128 (2101–2156) | 2058 |

- v2 keeps the ordering of v1; keys180 leads Phase 4 by 61 Elo (v1: 93). The two 20M seeds agree within
  4 Elo, so seed noise at 20M is small next to the game noise.
- Scores against Stockfish 1900 drop from v1 (keys180 0.803 → 0.732): book openings don't follow the
  model's own preferred lines. v2 numbers are therefore not comparable with v1 ones.
- 20M pilot arms are judged against the ray_keys pair (mean 2130).

### P1. 20M pilot: depth vs GAB, and distillation (2026-12-11, $3.84: 2 g6e.xlarge spot + 1 c7i.4xlarge)

- **Hypotheses.** (a) The 170K GAB parameters buy more as extra layers: `deep10` = keys relations, no
  GAB, 10 layers × 96, MLP ×1.9 (972,329 params); `deep14` = 14 × 80 (981,889). (b) Soft targets from a
  stronger network help a capacity-bound student: `kd20` = the control architecture trained with half
  the policy target taken from keys180's softmax (online, `--teacher --kd-weight 0.5`).
- **Control:** ray_keys (keys180's architecture) at 20M, seeds s0/s1, v2 mean 2130.
- **Success criterion:** +25 Elo on the seed mean (above the paired noise), agreeing in sign on both
  seeds. **Stop:** an arm that is below control on validation loss and puzzles is not game-tested.
- **Config:** all arms identical to the control (Muon 0.02 + AdamW 0.003, WSD, EMA 0.998, `lichess_l`
  shards 0–9, 20M positions), two seeds each.

| Arm | Params | Puzzles s0/s1 | Val acc | Policy loss | SF1900 / 2200 / 2500 (s0; s1) | v2 Elo s0 / s1 | Mean vs control |
|---|---|---|---|---|---|---|---|
| control ray_keys | 980,841 | 73.57 / 73.46 | 53.6 | 1.512 | .580/.402/.322; .582/.412/.298 | 2132 / 2128 | — |
| deep10 | 972,329 | 74.36 / 73.83 | 53.85 | 1.504 | .650/.452/.332; .587/.513/.307 | 2177 / 2168 | **+42** |
| deep14 | 981,889 | 73.92 / 73.90 | 54.0 | 1.500 | .615/.512/.357; .640/.482/.392 | 2194 / 2205 | **+70** |
| kd20 | 980,841 | 75.32 / 75.28 | 54.67 | 1.483 | .668/.492/.372; .622/.513/.377 | 2211 / 2204 | **+77** |

- All three arms clear the bar on both seeds. deep14 beats deep10 by 28 Elo (at the edge of the noise)
  but trains 25% slower; for a long run where GPU time is cheap next to the budget, depth 14 is the
  better use of the parameters.
- Both changes clear the bar on both seeds. Distillation gives the largest gain seen in any 20M pilot
  (+77 Elo, +1.8 puzzle points); trading GAB for depth gives +42 at equal parameters and equal speed
  (deep10 24.4K pos/s vs 24.4K; deep14 18.3K).
- The KD gain comes from a teacher only ~70 Elo stronger than the final control at 180M, so a
  bigger teacher should give more. Online KD costs ~25% throughput (18.1K pos/s); precomputing the
  teacher's labels removes that cost for long runs.
- **Next:** T4 teacher (192×10, 4.0M params, keys + GAB) on all 254M positions, then label every shard
  (`pt/teacher_label.py`); the student long run uses deep10 (or deep14 if its games are better) with
  the precomputed labels. In parallel, 4M DAgger positions from keys180's own games labelled by
  Stockfish (75K nodes) for a fine-tune stage.

### P2. Depth + distillation, KD weight (2026-12-11, ~$3.2: 1 g6e.xlarge spot + 1 c7i.4xlarge games)

- **Hypotheses.** Depth (deep10) and KD add up; with a teacher stronger than the student, more weight on
  the teacher's target helps. **Arms:** deep10 + KD from keys180 at weight 0.5 (`dk5`) and 0.8 (`dk8`),
  two seeds, 20M positions, otherwise as P1. **Success:** dk5 ≥ kd20 + 25 (additivity); dk8 vs dk5 decides
  the weight.

| Arm | Puzzles s0/s1 | Policy loss | SF1900 / 2200 / 2500 (s0; s1) | v2 Elo s0 / s1 | Mean vs control |
|---|---|---|---|---|---|
| dk5 | 75.81 / 76.14 | 1.478 | .695/.493/.335; .667/.488/.348 | 2208 / 2201 | +75 |
| dk8 | 76.45 / 76.62 | 1.473 | .667/.510/.377; .668/.555/.373 | 2218 / 2233 | **+96** |

- **Partly additive.** KD is worth +77 on the control architecture but only +33 on deep10 at weight 0.5;
  dk5 (2205) does not beat kd20 (2208). Weight 0.8 is better on both seeds (+21 over 0.5, best 20M result
  so far: 2226). The extra teacher weight matters more than the architecture once KD is on.
- **Next (P4):** KD weight 1.0, and deep14 under KD, before fixing the long run's configuration.

### D1. DAgger data from keys180's games (2026-12-11, m7a.8xlarge spot, 3 h)

- **Rationale:** the diagnosis shows middlegame errors in positions the model itself reaches; Phase 6
  DAgger round 2 gave +27 Elo from 4M such positions. Labels: Stockfish 75K nodes, MultiPV as earlier
  rounds (`data/dagger/k1_*`).
- **Result:** 4M FENs from 61,440 games generated; the box hit its 3-hour cap after labelling 3.05M
  (`k1_000`-`005`, 500K each) plus a 50K validation set. Not relaunched: 3M is enough for one fine-tune
  stage; with r1/r2/sf the Stockfish-labelled pool is 9M positions.
- **Use:** fine-tune stage after the long student run (mixed with Lichess data), judged by v2 games.

### P3. Data reuse (2026-12-11, ~$1.1: 1 g6e.xlarge spot)

- **Question:** the long student run would see each of the 254M positions 2-3 times. Does a repeat cost
  much against fresh data? **Arm:** `ep2` = dk8's setup (deep10 + KD 0.8 from keys180, 20M positions seen)
  on 10M unique positions (lichess_l shards 0-4) seen twice; reference dk8 (20M unique, seen once).
  **Stop rule:** if ep2 is clearly worse (>0.01 policy loss or >0.5 puzzle points), the long run stays
  at one pass and adds DAgger data instead.

| Arm | Unique positions | Policy loss s0/s1 | Val acc | Puzzles s0/s1 |
|---|---|---|---|---|
| dk8 | 20M | 1.4732 / 1.4736 | 54.9-55.0 | 76.45 / 76.62 |
| ep2 | 10M ×2 | 1.4724 / 1.4685 | 55.0-55.1 | 76.58 / 76.64 |

- **Result:** a second pass is as good as fresh data at this scale (no measurable loss; game test folded
  into the P4 games box). With soft KD targets, the 254M positions can be used for 2+ epochs.

### P4. KD weight 1.0, depth 14 under KD (2026-12-11, g6e.xlarge spot, interrupted once and resumed)

- **Questions:** (a) does the KD-weight trend continue past 0.8 (`d10k10`: deep10, teacher target only)?
  (b) does deep14 keep its edge once KD is on (`d14k8`: deep14 + KD 0.8)? Reference dk8 (2226).
  **Success:** +25 Elo over dk8 on the seed mean; the long run takes the winner's settings.
- The spot box was reclaimed at step 14,000 of the third run; relaunched with the same user data, it
  resumed from the checkpoint in results.tgz (the T4 teacher box was reclaimed at the same moment and
  resumed from step 154,000 of 248,046).

| Arm | Params | Policy loss s0/s1 | Val acc | Puzzles s0/s1 | v2 Elo s0 / s1 |
|---|---|---|---|---|---|
| dk8 (ref) | 972,329 | 1.4732 / 1.4736 | 55.0 | 76.45 / 76.62 | 2218 / 2233 |
| d14k8 | 981,889 | 1.4679 / 1.4691 | 55.1 | 76.57 / 76.82 | 2229 / 2236 (mean 2233) |
| d10k10 | 972,329 | 1.4850 / 1.4861 | 54.6 | 76.01 / 76.36 | 2228 / 2225 (mean 2227) |
| ep2 (P3) | 972,329 | 1.4724 / 1.4685 | 55.05 | 76.58 / 76.64 | 2239 / 2230 (mean 2235) |

- **Result.** Every KD arm lands at 2226-2235: weight 1.0 = 0.8 in play (+1, though its loss on the Lichess
  labels is worse), deep14 +7 over deep10 (with P1's +28, a small but consistent edge), data reuse +9
  (confirms P3). None clears +25.
- **Conclusion (revised by P6, below): the teacher looked like the cap.** At 20M, KD students reach ~2230, about 45-50 Elo below their
  teacher keys180 (2279); architecture and weight changes move them by under 10. The lever is a stronger
  teacher (T4, in training) and more student training. Long-run settings: deep14, KD weight 0.8,
  2 passes over the 254M positions.

### P5. Depth 18 (2026-12-11, ~$1.9: 1 g6e.xlarge spot)

- **Hypothesis:** depth keeps paying past 14 layers (deep10 -> deep14 was +28 Elo in P1). **Arm:** `d18k8` =
  18 layers x 72, MLP x1.9, no GAB, keys relations (995,861 params) + KD 0.8 from keys180, 20M positions,
  2 seeds; reference d14k8. **Success:** +25 Elo; **stop:** no game test unless the proxies clearly improve.

| Arm | Params | Policy loss s0/s1 | Puzzles s0/s1 | Train speed (with online KD) |
|---|---|---|---|---|
| d14k8 | 981,889 | 1.4679 / 1.4691 | 76.57 / 76.82 | ~14.2K pos/s |
| d18k8 | 995,861 | 1.4664 / 1.4681 | 76.48 / 76.55 | ~13.0K pos/s |

- **Result:** a tie on the proxies (-0.001 loss, -0.2 puzzle points) at ~10% lower speed. Not game-tested
  (equal proxies have never produced a +25 Elo gap here, and P4 shows the teacher, not depth, is the cap).
  Depth 14 stays.

### T4. Distillation teacher (2026-12-11, ~$10: g6e.xlarge spot, 5.4 h incl. one spot interruption)

- **Rationale:** P1 showed KD from keys180 is the largest 20M gain (+77); a teacher 4× the student's size,
  trained on all 254M positions, should give better targets. Not subject to the 1M limit (only the final
  model is). **Config:** keys relations + GAB, 10 layers × 192, 8 heads, 3,989,561 params, Muon/AdamW +
  WSD as keys180, 254M positions (one pass), 13.6K pos/s on an L40S. Spot-reclaimed at step ~155K,
  resumed from its checkpoint (step 154,000).
- **Result:**

| Model | Params | Lichess val loss / acc | Puzzles | v2 Elo (95% CI) |
|---|---|---|---|---|
| keys180 | 980,841 | 1.452 / 55.8 | 77.9 | 2279 (2252-2307) |
| **T4** | 3,989,561 | **1.355 / 59.2** | **83.1** | **2422 (2394-2451)** |

  SF1900 / 2200 / 2500 scores .845 / .722 / .558. The loss was still falling 0.005 per 10K steps in the
  decay phase.
- **Next:** label every shard with T4's policy (running on the same box), then the long student run L1.
  P6 tests whether the 20M student follows the stronger teacher.

### P6. A stronger teacher at 20M (2026-12-11, ~$2.3: g6e.xlarge spot + c7i.8xlarge games)

- **Hypothesis (from P4):** the 20M KD students are capped by their teacher. **Arm:** `d14t4` = d14k8 with
  T4 (2422) in place of keys180 (2279) as the online teacher, 2 seeds. **Success:** +25 Elo over d14k8;
  if it holds, a bigger teacher (T5, 8.2M params, batch written) is next.

| Arm | Teacher | Policy loss s0/s1 | Val acc | Puzzles s0/s1 | v2 Elo s0 / s1 (mean) |
|---|---|---|---|---|---|
| d14k8 | keys180 | 1.4679 / 1.4691 | 55.1 | 76.57 / 76.82 | 2229 / 2236 (2233) |
| d14t4 | T4 | **1.4491 / 1.4493** | **55.8** | **77.08 / 77.65** | 2239 / 2240 (2240) |

- **Result: the hypothesis fails.** The better teacher moves every proxy (policy loss -0.019, the size of
  the whole deep10 -> kd20 step; accuracy and loss now equal keys180's after 180M positions) but play
  only +7 Elo. The 20M student with keys180-level policy metrics plays 40 Elo below keys180.
  Value loss is not the difference (0.524 vs 0.526).
- **Decision:** T5 is not built (stop rule). Policy metrics on Lichess positions no longer predict play
  at this level. Leading hypothesis: the remaining error is in positions the model reaches itself
  (G0: most lost win-chance is in its own middlegames), which neither Lichess data nor KD on Lichess
  positions covers. **Next (P7):** distil T4 on positions from model games.

### P7. On-policy distillation (2026-12-11, ~$2.0: g6e.xlarge spot + c7i.8xlarge games)

- **Hypothesis (from P6):** the remaining error is in positions the model reaches itself. **Arms:**
  fine-tune the P6 students (d14t4, 2240) for 8M positions with T4 KD 0.8 and Phase 6's fine-tune schedule
  (LR ×0.25, warmup 200, half decay). `ftdag`: 4M positions from model games (k1 from keys180's games,
  r2 from Phase 6's; Stockfish 75K-node labels) + 4M unseen Lichess. `ftctl`: 8M unseen Lichess.
  **Success:** ftdag ≥ ftctl + 25 Elo.

| Arm | Lichess val loss | Model-game val loss (k1 / r2) | Puzzles s0/s1 | v2 Elo s0 / s1 (mean) |
|---|---|---|---|---|
| base d14t4 | 1.449 | — | 77.08 / 77.65 | 2239 / 2240 (2240) |
| ftctl | 1.4536 / 1.4543 | 2.014 / 1.990 | 77.07 / 77.60 | 2250 / 2265 (**2258**) |
| ftdag | 1.4491 / 1.4492 | 1.954 / 1.931 | 76.84 / 77.51 | 2252 / 2258 (**2255**) |

- **Result: rejected.** On model-game positions the policy improves (-0.06 loss) but play does not
  (-3 Elo). Both fine-tunes gain ~+16 over their base from 8M more positions and a second decay.
- **Conclusion across P4-P7.** At 20M, nothing that changes *what* the student learns (teacher strength,
  KD weight, depth 14-18, position distribution) moves play by more than ~10 Elo, while *how much* it
  trains does (+16 for 8M more; 20M -> 180M was +149 without KD). The long run is the lever.
  DAgger stage dropped. **L1:** deep14 (981,889 params), KD 0.8 from T4's precomputed labels, 762M
  positions (3 passes over 254M, safe per P3/P4), single run.

### L1 / L1-long. Long distilled students (2026-12-11 ->, 2 g6e.xlarge spot, running)

- **Hypothesis (from P3-P7):** training length is the lever left. 20M -> 180M was +149 Elo without KD;
  KD 0.8 + depth 14 was +103 at 20M (2130 -> 2233); data reuse up to 2 passes costs nothing (P3).
  A 762M-position deep14 KD student should beat keys180 (2279) by a clear margin.
- **Config (both):** deep14 (`--rel-graph keys --no-gab --layers 14 --dim 80`, 981,889 params), Muon 0.02 +
  AdamW 0.003, WSD (warmup 500, last 25% decayed), EMA 0.998, batch 1024, all 126 Lichess shards
  (254M positions) with T4's precomputed soft labels, KD 0.8, seed 0. `tools/launch_student.sh`.
  - `l1_d14`: 762M positions (744,140 steps, 3.0 passes).
  - `l1long_d14`: 1.27B positions (1,240,234 steps, 5.0 passes). Run alongside L1 because both GPU
    spot slots were free and the decay phases are independent.
- **Success:** L1 >= keys180 + 40 (2319) in v2 games. L1-long >= L1 + 25; below that, the extra 2 passes
  were not worth their ~$22 and no further length runs are made.
- **Stopping conditions:** a spot interruption resumes from the 2000-step checkpoint (up to 4 relaunches);
  if the Lichess val policy loss at the start of decay is not below the P6 20M students' (1.449),
  the run is stopped early.
- **Progress (17:24 UTC):** L1 step 236,400, policy loss 1.439 (stable LR, before decay); L1-long step
  217,000, 1.429. No interruptions so far.
- **L1 finished (2026-12-12 00:47 UTC, 11.0 h, no spot interruptions).** EMA checkpoint `l1_d14_ema`
  (981,889 params), staged to `data/models/`:

| Model | Lichess val policy loss | Val acc | ChessBench test policy loss | Puzzles (10K) |
|---|---|---|---|---|
| keys180 | 1.452 | 55.8% | — | 77.9% |
| P6 best 20M student (d14t4) | 1.449 | 55.8% | — | 77.4% |
| **L1 EMA** | **1.401** | **57.5%** | 2.413 | **80.35%** |

  Every proxy moves well past keys180 (+2.45 puzzle points; at 180M, +1.5 points was worth +93 Elo), but
  P6 showed proxies stop predicting play at this level, so the verdict waits for games (batch `l1eval`:
  v2 one-pass, v2 top-5 lookahead, 300-game matches vs DeepMind 9M with and without lookahead).
- **L1 games (protocol v2, one pass):** 1900 0.792 (+200 =75 −25), 2200 0.623 (+136 =102 −62),
  2500 0.497 (+81 =136 −83). **Elo 2343 (2316–2371), +64 over keys180 (2279): success** (bar 2319).
  L1 is the new best model under 1M parameters. Training length was the lever, as P3–P7 predicted.
- **L1 + one-ply lookahead (top 5, a = 2; separate line, 6 passes per move):** 1900 0.850, 2200 0.713,
  2500 0.593. **Elo 2434 (2406–2463), +91 over L1 one-pass**, the same gain as on keys180 (+95). Above
  the 4M teacher T4 one-pass (2422) and 40 below DeepMind's 9M model (2474, ~35 passes per move).
- **L1 vs DeepMind 9M, head-to-head** (`pt/match.py`, 150 v2 openings × both colours, 300 games each):

| Our engine | Passes / move | W / D / L | Score | Elo vs 9M (95% CI) |
|---|---|---|---|---|
| keys180 (B1) | 1 | +11 =175 −114 | 0.328 | −124 (−149 to −100) |
| L1 | 1 | +23 =170 −107 | 0.360 | −100 (−126 to −75) |
| L1 + lookahead top 5 | 6 | +43 =190 −67 | 0.460 | **−28 (−52 to −4)** |

  Consistent with the Stockfish ladder (L1 −131, L1+LA −40 vs 9M's 2474). The 9M model uses 9.1× the
  parameters and ~6× the forward passes of L1+LA.

### B1. External baseline: DeepMind's 9M model under protocol v2 (2026-12-11, c7i.8xlarge spot)

- **Why:** our Elo scale is our own. The released 9M action-value model of "Grandmaster-level chess
  without search" (Ruoss et al. 2024; 8,954,240 params) anchors it. **Setup:** `pt/dm9m.py` runs the
  released checkpoint (raw params, step 6.4M) exactly as the repo's ActionValueEngine plays: one forward
  pass per legal move (about 35 per position), argmax of the expected win probability, repetition-claim
  moves scored 0.5. Check: 87.7% on the first 300 puzzles (paper: 85.5% on all 10K). Batch
  `infra/aws/batches/dm9m_cmds.sh`.

| Model | Params | Forward passes per move | SF 1900 | SF 2200 | SF 2500 | v2 Elo (95% CI) |
|---|---|---|---|---|---|---|
| DeepMind 9M (action value) | 8,954,240 | ~35 | 0.865 | 0.760 | 0.630 | **2474** (2444–2503) |
| T4 teacher (ours) | 3,989,561 | 1 | 0.845 | 0.722 | 0.558 | 2422 (2394–2451) |
| keys180 (ours, best < 1M) | 980,841 | 1 | 0.732 | 0.560 | 0.438 | 2279 (2252–2307) |

- **Result:** the 9M model is 195 Elo above keys180 and 52 above our 4M teacher. It loses only 47 of 900
  games; 337 of its draws are threefold repetitions.
- **Reading:** per move it spends about 35 × 9M ≈ 300M parameter-passes against our 1M. It is
  "searchless" but scores every legal move separately, a one-ply evaluation. Our policy head scores all
  moves in one pass. Beating it under the no-search rule with < 1M params is not a realistic target;
  matching it with a one-ply value lookahead (our value head on each child position) is a separate,
  clearly labelled question.
- **Head-to-head** (`pt/match.py`, 150 v2 openings × both colours, 300 games): keys180 +11 =175 -114 against
  the 9M model, score 0.328, **-124 Elo (95% CI -149 to -100)**. The direct gap is smaller than the 195
  implied by the Stockfish scale (head-to-head gaps between similar engines are usually compressed), and
  58% of games are draws. The first attempt crashed (a finished game was handed to the second engine);
  fixed in `pt/match.py` and re-run.
- **Use:** the final model plays the same match. Closing this 124-Elo gap is the headline comparison.

### LA0. One-ply value lookahead, puzzle pilot (2026-12-11, $0: session container CPU)

- **Question (from B1):** the 9M model scores every legal move with a separate forward pass. Does our own
  value head, applied to each child position, add strength at < 1M params? This changes the claim from
  "one forward pass per move" to "one forward pass per legal move" (DeepMind's own rule), so it is reported
  separately and needs the user's decision before it counts as the final protocol.
- **Setup:** `tools/lookahead_puzzles.py`, keys180_final, first 2,000 puzzles. Child score = 1 − child value
  (mate 1.0, stalemate / repetition / dead draw 0.5). Hybrid = log policy + a × logit(child score).

| Move choice | Puzzles | Forward passes per move |
|---|---|---|
| Policy argmax (current protocol) | 77.9% | 1 |
| Value, top 3 policy moves | 83.0% | 4 |
| Value, top 5 policy moves | 83.7% | 6 |
| Value, all legal moves | 83.6% | ~35 |
| Hybrid a = 0.5 / 1 / 2, all moves | 82.2% / 83.4% / **84.7%** | ~35 |

- **Result:** +6.8 puzzle points for the hybrid, near the 9M model's 87.7% on the first 300 (85.5% on all
  10K). Most of the gain comes from the top 5 moves alone. For scale: +1.5 puzzle points was worth +93 Elo
  at 180M positions (keys180 vs p4).
- **Next:** v2 games for keys180 with the hybrid (LA1), then the same for the final model, reported beside
  its one-pass Elo.

### LA1. One-ply value lookahead, games (2026-12-11, ~$0.4: c7i.8xlarge spot, reclaimed once and relaunched)

- **Hypothesis:** LA0's +6.8 puzzle points carry into games. **Success:** ≥ +40 Elo over keys180's one-pass
  2279 under protocol v2. **Stop:** if under +20, drop lookahead.
- **Config:** `pt.play data/models/keys180_final --lookahead {5,999} --la-weight 2 --avoid-repetition`,
  protocol v2 (900 games each). The first box was reclaimed after the 1900 level (0.815); the relaunch
  re-ran everything.

| Engine | Passes / move | 1900 | 2200 | 2500 | Elo v2 (95% CI) | vs one-pass |
|---|---|---|---|---|---|---|
| keys180, policy (one pass) | 1 | 0.732 | 0.560 | 0.438 | 2279 (2252–2307) | — |
| keys180 + lookahead, top 5 | 6 | 0.803 | 0.675 | 0.517 | **2374 (2346–2402)** | **+95** |
| keys180 + lookahead, all moves | ~35 | 0.785 | 0.653 | 0.532 | 2364 (2337–2392) | +85 |
| DeepMind 9M (B1, for scale) | ~35 | 0.865 | 0.760 | 0.630 | 2474 (2444–2503) | — |

- **Conclusion:** success. Lookahead over the top 5 policy moves adds +95 Elo at 6 forward passes per move;
  scoring every legal move adds nothing more (+85, within noise). It closes about half of the 195-Elo
  gap to the 9M model, which uses ~35 passes per move and 9× the parameters. Reported as a separate
  line ("policy + 1-ply value, top 5"); the one-pass Elo stays the headline protocol.
- **Next:** run the final student (L1, then L1-long) both ways: one-pass and top-5 lookahead.

### LA2. Two-ply lookahead, puzzle pilot (2026-12-12, $0: session container CPU)

- **Hypothesis:** looking one reply deeper (our top k1 moves × the opponent's top k2 replies by policy, value
  head on each grandchild) adds to LA1's gain. **Success:** ≥ +2 puzzle points over one-ply top 5 on the
  same puzzles, before any game test. **Stop:** otherwise, no games.
- **Setup:** `tools/lookahead2_puzzles.py`, keys180_final, first 300 puzzles (one-ply numbers from
  `pt.engine.puzzle_accuracy` on the same 300).

| Move choice | Passes / move | Puzzles (300) |
|---|---|---|
| Policy (one pass) | 1 | 82.0% |
| One-ply, top 5, hybrid a = 2 | 6 | **86.7%** |
| Two-ply 5×3, opponent's reply = lowest value for us | ~21 | 83.7% |
| Two-ply 5×3, opponent replies by the hybrid rule | ~21 | 84.0% |
| Two-ply 5×3, mean of one-ply and two-ply scores | ~21 | 86.7% |
| Two-ply 5×5 / 8×3, opponent by hybrid | ~31 / ~33 | 84.0% / 84.0% |

- **Conclusion:** failure. Deeper search on this value head scores below one-ply; the grandchild values
  are too noisy, and the opponent's top-3 policy replies miss refutations. No game test. One-ply top 5
  stays the lookahead setting.

### Plan after L1-long (written 2026-12-12 01:20 UTC, before its result)

Free GPU slot during L1-long's remaining ~7 h left idle on purpose: no candidate run has an expected gain
that a 900-game test can resolve (±25 Elo) at a cost below waiting for L1-long's answer on more passes.

1. **L1-long evaluation** (`l1eval`-style batch, ~$1.5). Decision rule as pre-registered: ≥ L1 + 25 (2368)
   means passes 4–5 still pay.
2. **Weight averaging (S1, ~$0 + $1 games).** L1 and L1-long share seed, data order and the first
   ~558K steps, so their EMA weights sit in one basin. Average them; run games only if the soup beats
   the better parent on Lichess val policy loss and puzzles locally. Success: ≥ best parent + 15.
3. **If passes 4–5 did not pay** (L1-long < L1 + 25): data repetition is saturated. Fresh positions are
   the remaining lever, but the 254M positions already are (nearly) the whole Lichess cloud-eval
   database; the next source would be ChessBench's state-value set (~530M Stockfish-scored positions,
   tens of GB to fetch and convert, plus T4 labelling and a run of L1's length: > $35 all in). Run it
   only if a pilot shows it beats repeated Lichess data and the estimate leaves ≥ $15 for evaluation
   and storage; otherwise stop.
4. **Otherwise** stop: write the final analysis with the best of L1 / L1-long / soup.

### L1-long finished (2026-12-12 08:23 UTC, 18.3 h, 1.27B positions = 5 passes)

| EMA checkpoint | Lichess val pol / acc | ChessBench test pol | Puzzles (10K) |
|---|---|---|---|
| L1 (3 passes) | 1.401 / 57.5% | 2.413 | 80.35% |
| L1-long (5 passes) | 1.3955 / 57.7% | 2.415 | 80.79% |

Proxies move by about a third of what keys180 → L1 moved, so the pre-registered +25 bar looks unlikely;
games decide. Its `l1longeval` box (one-pass, top-5 lookahead, matches vs DeepMind 9M) waits for spot
vCPU quota (32): the MCTS box (below) holds all of it. Checkpoint: `data/models/l1long_d14_ema`.

### M1. PUCT tree search on L1 (2026-12-12, reported separately from the one-pass headline)

- **Rationale.** LA1 showed the value head adds +91 at 6 evaluations per move; DeepMind's Table 1
  (arXiv 2402.04494v2) shows 400 MCTS simulations adding +566 to Leela's T82 policy and +693 to
  AlphaZero's. L1's network is unchanged (0.98M params); only inference changes. Asked for by the user.
- **Code.** `pt/mcts.py` (~140 lines): PUCT (c_puct 2, FPU reduction 0.3, priors = policy softmax), value
  head at leaves, twofold repetition / stalemate / 50-move as draws inside the tree; all games of a level
  searched in lockstep so each round's leaves go through the network as one batch. Hooks: `pt.play --mcts N`,
  `pt.match` name `@mcts<N>`, batch `infra/aws/batches/mcts_games_cmds.tmpl.sh` (4 levels in parallel,
  each pinned to a quarter of the CPUs, Stockfish pool sized to that quarter).
- **Protocol.** v2 openings (150 × both colours) at 1900/2200/2500/**2800** (2800 added: the search
  version would otherwise saturate the ladder), Stockfish 19 at 50 ms; our side runs a fixed number of
  simulations, untimed, as in every earlier line. Reported as Elo at N simulations per move.
- **Puzzle sweep** (first 1,000 puzzles, $0): policy 80.8%; 128 sims 95.6–96.5% across c_puct 1/2/3.5,
  FPU 0/0.3, prior temperature 1/1.5. Differences are within noise (±1.2%), so the defaults are kept.
- **Success criterion:** ≥ one-pass + 150 at 128 sims. Stop: no larger sims run unless 128 → 32 shows
  the curve still rising steeply.
- **Games** (c7i.8xlarge spot, 07:24–08:25, i-033811b2b684e4d1a). Two of the eight level processes were
  killed silently (no traceback; ~1,200 Stockfish processes on a 64 GB box: OOM): s128 @ 1900 and
  s32 @ 2200. Elo is the MLE over the six levels that finished (900 games per setting); the template now
  runs levels one at a time and skips finished ones, so a later box can fill the gaps.

  | L1 per move | 1900 | 2200 | 2500 | 2800 | Elo (95% CI) |
  |---|---|---|---|---|---|
  | 1 eval (one pass, headline) | 0.792 | 0.623 | 0.497 | – | 2343 (2316–2371) |
  | 6 evals (top-5 lookahead) | 0.850 | 0.713 | 0.593 | – | 2434 (2406–2463) |
  | MCTS 32 sims | 0.942 | – | 0.712 | 0.402 | **2678 (2648–2707)** |
  | MCTS 128 sims | – | 0.960 | 0.878 | 0.548 | **2830 (2799–2861)** |

- **Conclusion: success** (+487 at 128 sims against the +150 bar; +335 at 32). Each 4× in simulations
  is worth ~+150 here, and the curve has not flattened by 128. Draws vs Stockfish 2800 are mostly
  threefold repetitions (182 / 209 at 128 sims): the search scores a repeat as a draw, so it takes one
  when it judges itself worse. Above 2500 the Stockfish `UCI_Elo` scale is less tested, so the
  absolute numbers there are less certain than the gaps between settings, which share opponents.
- Same network, same parameter count (981,889). This is an inference-time result and stays a separate
  line from the one-pass headline.

### S1. Weight averaging L1 + L1-long (2026-12-12, $0: session container CPU) — failure, no games

- Local check (first 20K Lichess val positions, 2,000 puzzles): L1 val pol 1.4233 / puzzles 80.45%,
  L1-long 1.4162 / 80.65%, **soup 4.047 / 1.55%**: the average is broken.
- Cause, checked: the two EMA weight sets are nearly orthogonal (cosine similarity 0.01–0.03 for most
  MLP and projection matrices, 0.76–0.82 only for the relation tables and piece embeddings). The plan's
  premise, that equal seed and data order keep the runs in one basin through their shared ~558K steps,
  was wrong: GPU nondeterminism grows over hundreds of thousands of Muon steps until the runs sit in
  different basins. Averaging needs runs forked from one checkpoint (e.g. a late-training branch).
- Stopping rule applied (games only if the soup beats both parents): dropped.

### XI1. Expert iteration pilot: distil L1's own MCTS into L1 (2026-12-12, pre-registered; est. ~$4)

- **Hypothesis.** P6/P7 found the student's play insensitive to teacher strength between keys180 (2279)
  and T4 (2422). L1's own 32-sim search (2678, M1) is a far larger step up (+256 over T4) and differs in
  kind: its targets correct the network's tactical misses rather than smoothing its judgement. AlphaZero
  and Leela train their policies on exactly this target.
- **Labels.** `pt/mcts_label.py`: 2M positions (500K from each of Lichess shards 100–103), L1 + 32-sim
  PUCT, target = root visit fractions over the stored move slots (checked locally: decode re-encodes
  2,997/3,000 positions exactly, the other 3 are boards python-chess rejects and keep the Stockfish
  target; at 16 sims the search's top move matches Stockfish's on 63% vs 57.5% for the policy).
  Control: T4's policy on the same 2M positions.
- **Arms.** Fine-tune L1 for 6M positions (3 passes), KD 0.8, LR ×0.25, warmup 200, half decay;
  `xi` (MCTS target) vs `xictl` (T4 target), seeds 0 and 1. Games: protocol v2 one-pass, all four.
- **Revision (09:22, before any result):** the first box labelled at 213 pos/s (Python-bound on 4 vCPUs),
  so 2M positions would have run into its 3 h cap. Terminated after 45 min (~$1.3); relaunched with 1M
  positions (250K per shard), 3M-position fine-tunes (still 3 passes), one search worker per vCPU.
- **Success:** xi ≥ xictl + 25 Elo (seed means). **Stop:** otherwise, and no scale-up.
  If it succeeds: label 20–40M positions with the better of L1 / L1-long and fine-tune at length.

### L1-long games (2026-12-12, c7i.8xlarge spot, protocol v2 one-pass)

| | 1900 | 2200 | 2500 | Elo (95% CI) |
|---|---|---|---|---|
| L1 (762M positions, 3 passes) | 0.792 | 0.623 | 0.497 | 2343 (2316–2371) |
| L1-long (1.27B positions, 5 passes) | 0.750 | 0.668 | 0.503 | **2347 (2319–2375)** |

- **Decision (pre-registered rule: ≥ L1 + 25): passes 4–5 did not pay** (+4, inside the noise). With
  P6/P7 (teacher strength between 2279 and 2422 moved 20M students by < 10), the one-pass 1M network is
  now limited by capacity, not by training length or teacher. Plan item 3 (fresh ChessBench data, > $35)
  is not taken: more data of the same kind is what passes 4–5 already tested. XI1 tests the one
  remaining kind of change, a target the network cannot produce itself (its own search).

### M1 addendum: puzzle ladder (first 1,000 puzzles, $0; `results/mcts_puzzle_*.jsonl`)

| L1 + MCTS sims | 1 (policy) | 8 | 32 | 128 | 512 |
|---|---|---|---|---|---|
| Solved | 80.8% | 87.0% | 92.7% | 96.0% | 98.3% |
| 2400–2799 band (45 puzzles) | 11% | 27% | 40% | 62% | 84% |

Still rising at 512 sims, so the game curve (2678 → 2830 for 32 → 128) is unlikely to have flattened
either. Higher counts are not game-tested: at ~6 ms per simulation in Python a 512-sim match costs
~4× the 128-sim one, and the absolute scale above Stockfish 2800 is not trustworthy enough to resolve it.
- **Full `l1longeval` (lookahead and DeepMind 9M matches, same box):**

  | | L1 | L1-long |
  |---|---|---|
  | v2 one-pass | 2343 (2316–2371) | 2347 (2319–2375) |
  | v2 top-5 lookahead | 2434 (2406–2463) | **2454 (2425–2484)** |
  | vs DM 9M, one-pass (300 games) | −100 (−126 to −75) | **−67 (−90 to −44)** |
  | vs DM 9M, lookahead | −28 (−52 to −4) | **−13 (−36 to +11)** |

  Each gap is inside its own noise, but all four favour L1-long (+4, +20, +33, +15). **L1-long is the
  final one-pass candidate.** With top-5 lookahead it is level with DeepMind's 9M model (CI spans 0).

### M2. MCTS-128 on the final candidate L1-long (2026-12-12, c7i.8xlarge spot, levels run one at a time)

| L1-long + 128 sims | 1900 | 2200 | 2500 | 2800 | Elo (95% CI) |
|---|---|---|---|---|---|
| score (300 games each) | 0.987 | 0.957 | 0.882 | 0.532 | **2819 (2788–2850)** |

All four levels completed (1,200 games). Matches L1's 2830 (three levels) within noise: the one-pass
tie carries over to search. This is the search line reported for the final checkpoint.

### XI1 training stage (2026-12-12 09:22–12:20 UTC, g6.2xlarge spot, $2.46 + $1.30 for the first box)

- **Labels:** 1M positions (250K each from train_100–103), L1 + 32-sim PUCT, 126–128 pos/s on 8 vCPUs
  (~2.2 h). T4 control labels on the same positions: 11.8K pos/s. Fine-tunes: ~9 min each on the L4 GPU.
- **Proxies (EMA, after 3M positions each):**

  | Arm | Lichess val pol | Val acc | Puzzles |
  |---|---|---|---|
  | L1 (start) | 1.401 | 57.5% | 80.35% |
  | xi_s0 / xi_s1 (own-search target) | 1.489 / 1.489 | 57.5% / 57.5% | 80.37% / 80.36% |
  | xictl_s0 / xictl_s1 (T4 target) | 1.404 / 1.404 | 57.4% / 57.4% | 80.24% / 80.39% |

  The xi arms' higher Lichess loss is expected: their target is sharper than and differs from the
  Stockfish/T4 mix the loss is measured against. Accuracy and puzzles are unchanged in every arm. Games
  (`xi1games`, c7i.8xlarge) decide; records in `results/xi1/`.

### XI1 result (2026-12-12 12:52 UTC, `xi1games`, c7i.8xlarge spot, protocol v2 one-pass, 900 games each)

| Arm | 1900 | 2200 | 2500 | Elo (95% CI) |
|---|---|---|---|---|
| xi_s0 (own 32-sim search as target) | 0.783 | 0.613 | 0.498 | 2337 (2310–2365) |
| xi_s1 | 0.792 | 0.653 | 0.495 | 2354 (2326–2381) |
| xictl_s0 (T4 target) | 0.760 | 0.695 | 0.480 | 2352 (2324–2380) |
| xictl_s1 | 0.778 | 0.643 | 0.535 | 2360 (2332–2388) |

- **Decision (pre-registered: xi ≥ xictl + 25): failure.** Seed means: xi 2346, xictl 2356, so
  xi − xictl = −10. Stopped, no scale-up. All four fine-tunes sit inside L1's band (2343, CI 2316–2371).
  Training on targets 300+ Elo stronger than the network (its own search) moved play no more than
  P6's stronger teacher did. The one-pass network cannot absorb what search knows at this size.
- **No checkpoint switch.** xictl_s1's 2360 is the best point estimate of the four, but it is the maximum
  of four draws from the same distribution, +13 over L1-long with overlapping intervals. Picking it would
  be selection on noise, so L1-long stays the final checkpoint (chosen before these games on four
  measures).
- **Cost:** $4.46 (first labelling box $1.30, labelling + fine-tunes $2.46, games $0.70).

## Final report (2026-12-12)

**Stopped at $101.10 of $150, leaving $48.90 unspent, on diminishing returns.** Every lever tested after L1 (3
passes) landed inside the ±25 Elo noise: passes 4–5 gave +4, the weight soup broke the model and XI1
gave −10. Each followed a pre-registered stop rule. The one lever not yet exhausted is a new
full-length run with a different parameter allocation. L1 alone cost $52.79, so that run does not fit
the remaining budget with room left for evaluation, and the 20M pilots (P1, P5) found no allocation
better than deep14 to justify it.

### 1–2. Final checkpoint and its Elo

**`l1long_d14_ema`**: **981,889 parameters** (the same count at play). Architecture: 64 square tokens,
14 pre-norm transformer layers at width 80, 8 heads, SwiGLU MLPs, learned relation biases on the attention
keys (`--rel-bias --rel-graph keys`, no GAB), bilinear policy head over 64×64 from-to logits,
sigmoid value head. Trained on 1.27B positions (5 passes over 254M Lichess cloud-eval positions). Each
policy target is 0.2 × Stockfish + 0.8 × the 4M teacher T4. Weights: `data/models/l1long_d14_ema.{safetensors,json}`,
mirrored to S3 `pawn-experiments/data/models/`.

| Play mode (protocol v2: Stockfish 19 UCI_LimitStrength, 50 ms/move, 150 book openings × 2 colours) | Games | Elo (95% CI) |
|---|---|---|
| **One forward pass per move (the goal's definition)** | 900 | **2347 (2319–2375)** |
| One-ply value lookahead over the top 5 policy moves | 900 | 2454 (2425–2484) |
| PUCT tree search, 128 simulations per move (`pt/mcts.py`) | 1,200 | 2819 (2788–2850) |

- **Against the starting point:** keys180, also < 1M, scored 2279 (2252–2307) on the same protocol:
  **+68 Elo one-pass**.
- **Against DeepMind's 9M searchless model:** that model scores 2474 on v2 and uses ~35 forward passes
  per move. Head to head, ours scores −67 (−90 to −44) one-pass and −13 (−36 to +11) with lookahead.
  That makes it level with a model nine times larger.

### 3. History: what each dollar bought

| Experiment | Cost | Finding (v2 Elo unless noted) | Kept? |
|---|---|---|---|
| G0/G0b audit + v2 baselines | $0.38 | keys180 2279; protocol fixed | protocol |
| P1 20M pilot | $4.08 | GAB → depth: +42 at equal params; deep14 +28 over deep10; KD +77 | depth 14, no GAB, KD |
| D1 DAgger data | $2.29 | 3.05M labelled positions from model games; used by P7 | no |
| T4 teacher (4M) | $15.50 | teacher 2422; soft labels for all 254M positions | yes (KD source) |
| P2 KD weight | $2.86 | KD 0.8 beats 0.5 by +21 | KD 0.8 |
| P3 data reuse | $1.35 | a second pass = fresh data | multi-pass |
| P4 KD 1.0, deep14 under KD | $3.55 | KD 1.0 = 0.8 (+1) | KD 0.8 |
| P5 depth 18 | $1.75 | proxies tie, 10% slower; no games | no |
| P6 stronger teacher at 20M | $2.28 | +7 for a 143-Elo stronger teacher | no |
| P7 on-policy distillation | $2.55 | −3 | no |
| **L1** (762M positions, 3 passes) | ~$20 | **2343: +64 over keys180** | yes |
| **L1-long** (1.27B, 5 passes) | ~$32 | 2347: +4 over L1; better on 3 side measures | **final** |
| B1 DeepMind 9M baseline | $0.77 | 2474; external anchor | — |
| LA0–LA2 lookahead | $0.57 | top-5 one-ply +91 (L1) / +107 (L1-long); two-ply worse | search line |
| M1/M2 MCTS | $2.59 | 32 sims 2678, 128 sims 2830 (L1) / 2819 (L1-long) | search line |
| S1 weight soup | $0 | broken model (runs in different basins) | no |
| XI1 expert iteration | $4.46 | −10 vs control | no |
| S3 storage (145 GB, one month) | $3.34 | — | — |
| **Total** | **$101.10** | **one-pass 2279 → 2347** | |

L1 and L1-long were recorded as one experiment (`l1_student`, $52.79 including their game boxes). The
split above is by GPU hours. Per-box detail: `python infra/aws/cost.py report`.

**Elo per dollar.** The +68 one-pass gain came almost entirely from three choices:
- depth for GAB (P1, ~$4);
- distillation (T4 + KD, ~$19);
- training to about 3 passes (L1, ~$20).

Everything after L1 (~$40, most of it L1-long's extra passes) bought certainty that the one-pass model had saturated, not Elo. Search added
+107 to +472 Elo for under $4, but it changes the play mode, so it is reported apart from the headline.

### 4. Reproducing the pipeline

All boxes are spot instances launched by the scripts below. Each records its cost with
`infra/aws/cost.py add`. Data: 126 Lichess cloud-eval shards (`data/lichess/train_000–125.npz`, built by
the earlier phases' `pt/` data tools), val `data/lichess/val.npz`.
1. **Teacher:** `infra/aws/batches/teacher_cmds.sh` trains T4 (4M params, one pass), then writes its
   policy for every shard with `pt/teacher_label.py` into `data/lichess_t/`.
2. **Student:**
   `tools/launch_student.sh l1long_d14 0.8 1270000000 --rel-graph keys --no-gab --layers 14 --dim 80`
   runs on one L40S for ~18 h. The 762M setting reproduces L1 in ~11 h. The template is
   `infra/aws/batches/student_cmds.tmpl.sh`.
3. **Evaluation:**
   - `TYPES=c7i.8xlarge tools/v2_games.sh <batch> <exp> <model>` plays the 900 one-pass games.
   - `TMPL=final_eval_cmds.tmpl.sh` adds lookahead and DeepMind 9M matches.
   - `TMPL=mcts_games_cmds.tmpl.sh` with `<model>:128` runs the MCTS games.
   - Locally: `python -m pt.play` / `pt.match` with `@la5` or `@mcts128` suffixes.
4. **Expert iteration (negative result, kept for reuse):** `pt/mcts_label.py`,
   `infra/aws/batches/xi1_cmds.sh`.

### 5. What worked, what failed, what limits the model

**Worked:**
1. **Depth at fixed parameters, paid for by dropping GAB.** +42 at equal parameters and speed, and
   deep14 a further +28 over deep10 (P1). It carried to the long runs.
2. **Distillation from a 4M teacher**, with each target 0.8 teacher + 0.2 Stockfish. The +77 at 20M
   was the largest single gain.
3. **Training length up to ~3 passes.** This made most of L1's +64; passes 4–5 added only +4.
4. **Search on top of the network** (separate line): +107 with a top-5 lookahead and +472 with
   128-simulation MCTS. Both need about 150 lines of code and no training. Puzzle accuracy was still
   rising at 512 simulations (98.3%).

**Did not pay:**
- Passes 4–5: +4.
- A stronger teacher: +7 at 20M (P6).
- XI1, training on the network's own search: −10.
- On-policy distillation (P7): −3.
- Depth 18: proxies tie.
- Weight averaging L1 + L1-long: broken model.
- Two-ply lookahead: worse than one ply on puzzles, because value errors compound two plies deep.

**Bottlenecks:**
- **Capacity of the one-pass network.** Three different kinds of extra signal now leave play
  unchanged: more passes, a stronger teacher, and the model's own search (+300 Elo above it). Only
  parameters, which the goal forbids, or test-time compute still move it. The ~982K parameters sit
  mostly in 14 blocks at width 80. Every allocation tried at 20M (depth 10/14/18, GAB vs relation
  biases) is at or below deep14.
- **The value head, for the search line.** MCTS uses only the network's value at the leaves, and that
  head was trained as an auxiliary loss. Training that puts more weight on the value is the next lever
  for search strength. It would not move the one-pass headline.
- **Evaluation resolution.** 900 games resolve about ±25–28 Elo. Late ideas had expected gains below
  that, so detecting them would need about 4× the games per comparison: $3–6 per arm in games
  alone.

**Ongoing cost.** The S3 data (145 GB) costs about $3.34 a month after this month. Deleting
`data/lichess_t/` and the XI1 shards keeps everything needed to reproduce the result except the teacher
labels, which T4 regenerates in about 6 GPU-hours (~$10).
