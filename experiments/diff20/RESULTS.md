# DIFF20 results

Design and decision rules: `DESIGN.md` (with its pre-launch amendment). Code and CPU checks:
`IMPLEMENTATION.md`. All arms: 13 × 256, no GAB, keys, WDL, KD 0.8, 20M positions from `lichess_l` 000–009,
seed 0. Validation on Lichess val with lines (EMA weights); puzzles: 10,000 Lichess puzzles.

## Training (2026-12-22, two spot L40S boxes, g6e.2xlarge for lack of g6e.xlarge capacity)

| Arm | Training speed | Val policy loss | Agrees with Stockfish | Line reply accuracy | Puzzles |
|---|---|---|---|---|---|
| B0 one pass (`n9_nogab`, 9M pilot) | 8,839 pos/s | 1.370 | 58.5% | – | 81.7% |
| R refine | 3,120 | 1.355 | 59.2% | 42.1% | 82.8% (2 / 3 / 6 passes: 81.7 / 82.8 / 82.8) |
| RW refine + world model | 3,140 | 1.355 | 59.2% | 42.5% | 82.7% (81.4 / 82.7 / 83.2) |
| D diffusion | 5,980 | 1.440 at T = 1 (1.456 at T = 2) | 56.4% at T = 1 (56.1% at T = 2) | 38.8% | T = 1 / 2 / 4 / 8: 77.8 / 77.5 / 77.1 / 76.9 |
| DW diffusion + world model | 5,890 | 1.436 at T = 1 (1.451 at T = 2) | 56.4% at T = 1 (56.1% at T = 2) | 39.6% | 78.0 / 77.6 / 77.5 / 77.1 |

- Diffusion puzzles read with the main line's first-move token instead of the policy head: D 77.0 / 76.9 /
  76.7 / 76.5, DW 77.1 / 77.2 / 77.1 / 76.8 (T = 1 / 2 / 4 / 8). The first-move token agrees with Stockfish
  56.1% of the time, the same as the policy head.
- World model, accuracy on the squares whose piece changes, 1 / 2 / 3 plies ahead along the main line:
  RW 52.1 / 40.0 / 34.8%, DW 60.9 / 51.2 / 41.8%. DW's targets are easier in training because some future moves
  are shown.

## Games (protocol v2: Stockfish 19 at 1900/2200/2500, 50 ms per move, 900 games, MLE with 95% interval)

Compute per move in layer-runs: B0 13; R/RW 25 (3 + 6 × 3 + 4); D/DW 13 × T, over 80 tokens instead of 64
(measured wall-clock: about 1.2–1.4 × T one-pass moves).

| Arm | Setting | Layer-runs | Elo (95% CI) |
|---|---|---|---|
| B0 | one pass (9M pilot) | 13 | 2367 (2339–2395) |
| R | 3 passes | 25 | **2396 (2368–2425)** |
| RW | 3 passes | 25 | 2386 (2358–2414) |
| D | T = 1 | 13 | 2276 (2249–2303) |
| D | T = 2 | 26 | 2279 (2252–2307) |
| D | T = 4 | 52 | 2268 (2241–2296) |
| D | T = 8 | 104 | 2280 (2253–2307) |
| DW | T = 1 | 13 | 2293 (2266–2321) |
| DW | T = 2 | 26 | 2278 (2250–2305) |
| DW | T = 4 | 52 | 2291 (2264–2319) |
| DW | T = 8 | 104 | 2229 (2202–2256) |

Secondary setting (`--no-commit-first`, pre-specified in the amendment; first moves never filled in):

| Arm | T = 2 | T = 4 | T = 8 |
|---|---|---|---|
| D | 2259 (2232–2286) | 2269 (2242–2296) | 2257 (2230–2285) |
| DW | 2264 (2237–2292) | 2271 (2243–2298) | 2261 (2234–2289) |

**Puzzles split by motif** (EMA; the visible / consequence theme lists of `experiments/interp/A3_mistakes.md`,
2,251 visible and 2,054 consequence puzzles):

| Arm | Setting | All | Visible on the board | Needs a consequence |
|---|---|---|---|---|
| R | 3 passes / 6 passes | 82.8 / 82.8% | 98.4 / 98.5% | 65.1 / 65.0% |
| RW | 3 passes / 6 passes | 82.7 / 83.2% | 98.2 / 98.4% | 65.3 / 66.0% |
| D | T = 1 / 2 / 4 / 8 | 77.8 / 77.5 / 77.1 / 76.9% | 97.5 / 97.3 / 97.2 / 96.9% | 57.3 / 57.4 / 56.7 / 56.2% |
| DW | T = 1 / 2 / 4 / 8 | 78.0 / 77.5 / 77.5 / 77.1% | 97.6 / 97.6 / 97.4 / 97.5% | 58.0 / 57.2 / 57.4 / 57.2% |

## Decision rules (as written in DESIGN.md)

1. **Diffusion vs refinement: not met.** Best diffusion setting at T ≤ 2 is DW T = 1, 2293, against the bar of
   R + 25 = 2421. The best at any T is also 2293, against R + 40 = 2436. Refinement is about 100 Elo stronger.
2. **More steps pay: not met.** D: T = 8 2280 vs T = 2 2279 (+1). DW: T = 8 2229 vs T = 2 2278 (−49). Puzzles
   fall slightly with every extra step in both arms.
3. **World model helps: not met.** RW − R = −10 Elo. DW − D at the same T: +17, −1, +23, −51. Consequence
   puzzles: RW +0.2 points over R at 3 passes (+1.0 at 6 passes), DW +0.7, −0.2, +0.7, +1.0 over D; none
   reaches +2.
4. **Go / no-go for a full run: no-go.** The best arm is R at 2396, B0 + 29, against the bar of B0 + 60.

Secondary setting: never filling in first moves does not rescue diffusion. It is 0 to 20 Elo below the
primary setting at T = 2 and 4, and above it only at DW T = 8 (+32), where the primary setting had collapsed.

## What this pilot shows

- **Line refinement is real but modest at this size:** +29 Elo over one pass without GAB, at about twice the
  compute per move. Extra passes still buy nothing (puzzles 82.8% at 3 and at 6).
- **Predicting future boards does not help** either method here. The board predictions are learned (about
  half the changed squares right one move ahead), but they do not change the move.
- **This diffusion recipe hurts the network before any denoising.** At T = 1 a diffusion model is a one-pass
  player with blank line tokens, yet it plays 74–91 Elo below the one-pass baseline, and solves about 8 points fewer
  consequence puzzles than refinement (57–58% against 65%; the baseline's split was not computed). Training the board's policy and value on passes where true future moves are visible
  teaches it to rely on information it never has at play time. That is a flaw in this training recipe, not a
  verdict on diffusion over future moves in general (Ye et al. report large gains at their scale; in their
  setup the action is, as far as we read the abstract, part of the denoised sequence rather than a separate
  head trained on noisy passes).
- **What a fair retry would change** (a new arm, not a re-reading of this one): train the board's policy and
  value only on a pass where nothing is shown (t = 1), with the denoising loss on separate noisy passes; or play
  the denoised first-move token, as Ye et al. do, instead of the policy head.

## Cost

$17.39: box a $8.22 (R, RW; g6e.2xlarge), box b $4.68 (D, DW), games $4.48 (two c7i.8xlarge boxes). Estimate
was ~$15. Overall spend: $154.39 of the $250 cap.

## Follow-up DS: the fixed recipe (`--diff-clean-board`; rules in DESIGN.md, "Follow-up DS")

Trained 2026-12-23 on one g6e.xlarge (i-034aab48fbd9f9e07), 3,250 pos/s (two passes per step), about 1.7 h.

**Validation (EMA), agreement with Stockfish's best move:**

| Arm | Empty scratchpad (T = 1) | T = 2, policy head | Main line's first-move token | Line reply accuracy |
|---|---|---|---|---|
| D | 56.4% (loss 1.440) | 56.1% (1.456) | 56.1% | 38.8% |
| **DS** | **57.6% (1.403)** | 44.1% (1.693) | 57.2% | 39.7% |
| B0 / R (reference) | 58.5% / 59.2% | | | |

**Puzzles (EMA), policy head / first-move token:**

| Arm | T = 1 | T = 2 | T = 4 | T = 8 |
|---|---|---|---|---|
| D | 77.8 / 77.0% | 77.5 / 76.9% | 77.1 / 76.7% | 76.9 / 76.5% |
| **DS** | **80.1** / 79.4% | 34.8 / 79.3% | 23.1 / 79.3% | 19.0 / 78.9% |
| B0 / R (reference) | 81.7% / 82.8% | | | |

Reading before games:
- **The leak was real.** With nothing filled in, DS beats D by 1.2 points of agreement and 2.3 points of
  puzzles; the gap was there at every checkpoint (1.3–1.9 points). It does not close the gap to one pass
  (−0.9 agreement, −1.6 puzzles against B0).
- **The fix breaks the policy head after the first step.** Trained only on an empty scratchpad, the policy is
  lost once its own predictions fill it in (puzzles 80 → 35 → 23 → 19%). The old recipe over-trusted the
  scratchpad; this one cannot read it at all.
- **The denoised line gains nothing from more steps.** Its first-move token holds 79.3–79.4% from T = 1 to 4
  and falls at 8; denoising refines the later moves of a line, not the first.

**Games (protocol v2).** The first games box (i-00e98958bfecd401d) was reclaimed by AWS 26 minutes after launch
(spot, no capacity), after T = 1 and T = 2; the other five settings ran on a second box (i-08d60f6b3eb4f7032).

| DS setting | Layer-runs | Elo (95% CI) |
|---|---|---|
| T = 1 (empty scratchpad) | 13 | **2325 (2298–2353)** |
| T = 2, policy head | 26 | 2093 (2065–2120) |
| T = 4, policy head | 52 | 1842 (1810–1874) |
| T = 8, policy head | 104 | 1732 (1693–1768) |
| T = 2, first-move token | 26 | 2297 (2270–2325) |
| T = 4, first-move token | 52 | 2305 (2278–2333) |
| T = 8, first-move token | 104 | 2301 (2274–2329) |

References: D at T = 1 2276, best D/DW 2293, B0 2367, R 2396.

**DS rules (as written in DESIGN.md, "Follow-up DS"):**
1. **Diagnosis: partly met, so not met.** DS at T = 1 is 2325: above D + 40 = 2316 (the fix is worth +49), but
   below 2342 (within 25 of B0). Training the policy on shown future moves explains about half of diffusion's
   deficit at T = 1; DS is still 42 below one pass.
2. **Diffusion helps: not met.** The best setting at T ≥ 2 is the first-move token at T = 4, 2305, below
   DS T = 1 + 25 = 2350, and below DS T = 1 itself.
3. **Diffusion vs refinement: not met.** Best at T ≤ 2 is 2325 against 2421; best at any T is 2325 against 2436.
4. **Full run: no-go.**

**Conclusion of the diffusion line.** Two recipes, eleven playing settings, and denoising never beat the
empty-scratchpad pass of the same network. The first recipe's leak was real and cost about 50 Elo; fixing it
leaves a model that is still about 40 Elo below a plain one-pass network of the same size, because the 80-token
network shares its capacity with the line task. The denoised line's first move plays the same as the policy at
T = 1 (2297–2305 against 2325) and does not improve with steps. At 9M parameters and 20M positions, refinement (+29
over one pass) is the only form of "imagining the future" here that pays, and only modestly.

**Cost of the follow-up:** $6.85 by the ledger (training $3.90; games $2.95, of which the reclaimed box's $2.17
is an upper bound: it ran about half an hour, but the ledger counts it until it was last seen). DIFF20 in total
$24.24; overall spend $161.24 of $250.
