# Improving Pawn: a 1M-parameter chess transformer, retrained from scratch

Pawn (d3xvn/pawn) is a 1M-parameter encoder-only transformer that picks a chess move with one
forward pass and no search. Its released model solves 74.6% of DeepMind's 10K Lichess puzzles and
rates about 2109 against limited-strength Stockfish 19. This project ported it to PyTorch, tested
changes on GPU spot instances on AWS, and retrained it at full scale.

All puzzle numbers are on the same 10K puzzle set, scored by DeepMind's protocol. Model size stays
at about 1M parameters throughout.

## Results at a glance

| Model | Training positions | Puzzles | Elo vs Stockfish 19 |
|---|---|---|---|
| Released Pawn | 60M | 71.9% | 2073 |
| Released Pawn | 180M | 74.6% | 2109 |
| Released Pawn, re-measured on our match harness | 180M | 74.6% | 2096 |
| This project, Phase 4 | 180M | **76.4%** | 2132 |
| Phase 6 DAgger, round 2 | +16M fine-tune | 76.2% | **2159** |
| Phase 6 Lichess-only control, round 2 | +16M fine-tune | 75.5% | 2132 |

Elo is estimated from 600 games (200 at each of Stockfish 1600, 1900 and 2200) and has a standard
error of roughly ±15–20. The first two rows quote the Pawn README; the rest were measured here with
one harness. Phase 4 beats the released model by 1.8 puzzle points and about 36 Elo at the same data
and size. Round-2 DAgger adds another 27 Elo, about one standard error, so it is suggestive rather
than proven.

## Phase 1: ablations at 2M positions (2 seeds each)

| Change | Params | Puzzles | Val move accuracy |
|---|---|---|---|
| Baseline (4 heads) | 942K | 52.2 ± 0.2 | 45.4% |
| 8 attention heads | 959K | **53.8 ± 0.1** | 46.1% |
| Static 2D relative-position bias | 949K | 53.3 ± 0.3 | 45.7% |
| Mask illegal moves in the policy loss | 942K | 52.7 ± 0.3 | 45.6% |
| Relative bias + 8 GAB templates | 908K | 53.5 ± 1.0 | 45.3% |
| Relative bias instead of GAB | 926K | 51.7 ± 0.5 | 44.8% |
| Narrower MLP (1×) | 910K | 52.3 ± 0.4 | 45.5% |

The board-conditioned attention bias (GAB) carries real weight: replacing it with a static bias
lost 0.6 points. More heads and a static relative bias both helped and stack.

## Phase 2: combine and verify

"Best" = 8 heads + relative bias + legal-move masking (973K params).

| Config | Positions | Seeds | Puzzles | Val accuracy |
|---|---|---|---|---|
| Baseline | 2M | 3 | 52.6 ± 0.5 | 45.4% |
| Best | 2M | 3 | **54.7 ± 0.5** | 46.5% |
| Baseline | 20M | 1 | 69.5 | 51.9% |
| Best | 20M | 1 | **71.2** | 52.8% |

The gain holds at 10× the data: +2.1 points at 2M, +1.7 at 20M.

Speed: 8 heads give a head size of 12, which PyTorch's fused attention kernels don't handle well,
so the best config trained 2× slower. Zero-padding the head size to 16 inside attention gives
identical outputs and made it 1.76× faster, back to about 10.7K positions/s on one L4 GPU.

## Phase 3: better targets

| Config (20M positions) | Puzzles (policy) | Puzzles (q-head play) |
|---|---|---|
| Best | 71.2 | — |
| Best + action-value (q) head on Lichess multi-PV evals | 71.2 | 70.1 |
| q head trained only on ChessBench action values | 10.9 | 50.4 |
| Lichess + ChessBench action values, 40M | 71.1 | 71.8 |

A per-move action-value head neither helped nor hurt the policy. ChessBench's training bags turned
out to hold about one (position, move) pair per position, so they can supervise only the q head,
not a full policy target. Mixed with Lichess data over 40M positions, the q head reached 71.8% when used to
pick moves, 0.7 points above the same model's policy head (71.1%). That is a small edge for the extra
labels, but the policy itself gained nothing, so the Phase 4 run kept the plain best config.

## Phase 4: full 180M run

Best config + head padding, 180M Lichess positions, the released model's schedule.

| Positions seen | Puzzles |
|---|---|
| 51M | 71.1% |
| 102M | 73.7% |
| 154M | 74.5% |
| 180M (final, EMA weights) | **76.4%** |

Matches against Stockfish 19 (`UCI_LimitStrength`, 50 ms/move, repetition filter on), 200 games
per level:

| Opponent | Phase 4 (W–D–L, score) | Released Pawn (score) |
|---|---|---|
| Stockfish 1600 | 159–30–11, 0.870 | 0.840 |
| Stockfish 1900 | 122–53–25, 0.743 | 0.688 |
| Stockfish 2200 | 68–79–53, 0.537 | 0.527 |
| Estimated Elo | **2132** | 2096 |

## Phase 5: MLX hand-off

*The MLX export tool and patch were later removed from the repo along with the original MLX code.*

`pt/export_mlx.py` writes weights the original MLX code loads once a 12-line patch adds the relative-position
bias option (it drops the unused q-head weights). MLX and PyTorch outputs agree to about 2e-5 on 256 random positions, with the same best
move on every one. The Phase 4 model scores exactly 72.65% on the first 2,000 puzzles in both engines.
The final round-2 DAgger model scores 74.8% on the first 1,000 in both. Shipped weights:
`pawn-p4-mlx` (best puzzles) and `pawn-dagger-mlx` (best Elo).

A pure-JavaScript port of the forward pass also runs both models in the browser. It agrees with
PyTorch on 40/40 positions, with logits within 0.025.

## Phase 6: DAgger (on-policy relabelling)

The released model matches Stockfish's best move 54% of the time on Lichess positions but only 47%
on positions from its own games. DAgger targets that gap: play the model (self-play and against
Stockfish 1600–2500), relabel 2M of its positions with Stockfish 19 MultiPV-5 at 75K nodes, and
fine-tune on them mixed 50/50 with fresh Lichess data. A control fine-tunes for the same number of
steps on fresh Lichess data only.

All fine-tunes run 8M positions (7,812 steps) at a quarter of the Phase 4 learning rate. Round 2
starts from the round-1 models and adds a fresh 2M positions from the round-1 DAgger model's own
games. A third arm, added after round 1, replaces the model's own games with 2M positions from
Stockfish self-play, labelled the same way.

| Model | SF 1600 | SF 1900 | SF 2200 | Elo | Puzzles |
|---|---|---|---|---|---|
| Phase 4 (start) | 0.870 | 0.743 | 0.537 | 2132 | 76.4% |
| Control, round 1 | 0.865 | 0.682 | 0.615 | 2137 | 76.1% |
| DAgger, round 1 | 0.863 | 0.760 | 0.540 | 2137 | 76.4% |
| Stockfish self-play arm | 0.870 | 0.720 | 0.593 | 2145 | 75.2% |
| Control, round 2 | 0.873 | 0.718 | 0.560 | 2132 | 75.5% |
| **DAgger, round 2** | **0.895** | 0.740 | 0.585 | **2159** | 76.2% |

Policy loss (cross-entropy against the labels) on each validation set; lower is better. "Own
games" sets are positions from the named model's games, relabelled by Stockfish.

| Model | Lichess (cloud evals) | ChessBench (Stockfish) | Round-1 games | Round-2 games | SF self-play |
|---|---|---|---|---|---|
| Phase 4 | **1.476** | 2.421 | 2.023 | 2.007 | 2.050 |
| Control, round 2 | 1.481 | 2.441 | 2.026 | 2.011 | 2.054 |
| Stockfish self-play arm | 1.499 | 2.244 | 1.931 | 1.914 | **1.940** |
| DAgger, round 2 | 1.488 | **2.216** | **1.887** | **1.872** | 1.955 |

What this shows:

- **Stockfish relabelling moves the policy a lot; Lichess data doesn't.** Both relabelled arms cut
  policy loss against Stockfish by 0.1–0.2 nats on every Stockfish-labelled set, including
  ChessBench's, which none of them trained on. The Lichess control barely moves. The price is a
  slightly worse fit to the Lichess cloud-eval labels (1.476 → 1.488).
- **The model's own positions beat Stockfish's.** DAgger fits Stockfish better than the self-play
  arm everywhere except on the self-play arm's own positions. That is the distribution-shift
  argument for DAgger.
- **Play improves less than the losses suggest.** Top-1 move accuracy rises by under a point, and
  only round 2 shows an Elo gain clearly above the controls (+27). The direction is consistent:
  DAgger +5 then +27, control +5 then 0. But confirming it would take about 3,000 games per model.
- **Puzzles don't track play here.** The self-play arm lost 1.2 puzzle points while holding its Elo.
  Puzzle accuracy alone is a poor guide to fine-tuning choices, as Beyond Search-Imitation (2026)
  also found.

The likely limit is volume: 4M relabelled positions against 180M of pre-training. More rounds or
larger rounds, mixed into a longer main run, are the natural next step.

## Cost

AWS Cost Explorer isn't readable with this project's credentials, so these are estimates from
instance-hours at the spot prices seen tonight.

| Item | Hours | Estimate |
|---|---|---|
| GPU training, all phases (L4, spot; 10.5 h of pure training) | about 22 box-hours | $10–14 |
| Phase 6 labelling CPU boxes (32-core spot, plus one 16-core on-demand) | about 13 box-hours | $8–9 |
| Data preparation CPU boxes, S3 storage and transfer | | $3–5 |
| **Total** | | **about $21–28** |

This is within the revised $20–25 plan, give or take the spot interruptions. Five spot reclaims cost
about 3 hours of re-run time between them.

## What to try next

In order of expected value per dollar:

1. **Train longer.** Puzzles rose steadily through the run (71.1% at 51M, 73.7% at 102M, 76.4% at
   180M). Part of the final jump is the learning-rate decay, but the trend suggests a longer schedule
   still pays. A 500M–1B-position run on fresh Lichess data costs about $5–12.
2. **Distil from a larger teacher.** Train a 10–20M-parameter teacher on Stockfish-labelled data,
   then train the 1M student on its full move distributions over about 1B positions, including the
   student's own games. Teacher labels are about 100× cheaper than Stockfish labels at 75K nodes, and
   a network's outputs are easier for a small network to learn than search results. This is how
   Leela's Chessformer gained 100+ Elo.
3. **Loop the layers.** Reusing the middle layers 2–4× with shared weights adds computation, not
   parameters, which targets the weak hard-puzzle bands (about 30% at 2000–2400). A 2M-position
   ablation costs about $3.
4. **Use a win/draw/loss or 128-bin value head**, as Chessformer and DeepMind's searchless model do.
5. **Add position history** (the last 7 positions), so repetition handling is learned rather than
   hard-coded in the player.
