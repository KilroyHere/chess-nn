# A1. Head atlas of the 9M model

Every one of the 104 attention heads of `weights/n9_full_ema` profiled the same way. Full per-head table:
[`atlas_n9.md`](atlas_n9.md); all numbers: `atlas_n9.json`; code: `tools/head_atlas.py` (on top of the
shared hookable model `tools/hooked.py`, which matches `pt/model.py` to 3e-5 in the logits).

**Data.** Fixed splits of the Lichess validation file (`tools/hooked.splits`, seed 2026): patterns,
attribution and ablations on 1,000 `test` positions; probes trained on 2,000 `dev` positions and scored on
1,000 `test` positions. Queries are the squares holding a piece of the side to move (as in `REPORT.md`).
Baseline agreement with Stockfish's best move on these positions: 56.5%.

## Summary

1. **Two thirds of the heads mostly read what they are told.** For 69 of 104 heads the attention pattern is
   closer to what the two bias terms produce alone (position table + relation input) than to what content
   (q·k) produces alone. 55 heads put ≥30% of their attention, at ≥4× chance, on one of the given
   relations: clear lines along ranks/files (17 heads), diagonals (14), squares a piece attacks (12),
   knight jumps (6), king adjacency (5), attackers (1). The 15×15 position table carries more of the
   across-square variation of the attention logits than the relation input does in every layer but the
   first (39–65% vs 7–31%).
2. **Six heads track a specific piece, and they are learned.** Content-driven (content-only attention closer
   to the real pattern than biases-only): L1.6 → the opponent's king (lift 11.0), L3.1 → the opponent's
   queen (17.6), L7.1 → own bishops (6.6), L11.2 → own king (11.5), L11.7 and L13.5 → own queen (9.7, 9.9).
   Lift = share of attention on squares with that piece / share of squares with that piece.
3. **Layer 1 is the only layer where single heads matter.** Summed over its heads, mean-ablating layer 1
   costs KL 2.75 from the unablated policy; every other layer sums to 0.04–0.16. Five layer-1 heads change
   the top move in ≥10% of positions (L1.7 76%, L1.6 48%, L1.3 23%, L1.2 19%, L1.1 13%), and two later
   heads just reach 10% (L3.3 12%, L3.4 11%). The noise floor (the least important head) is 0.7%; the
   median head changes the top move in 5% of positions, with KL 0.008.
4. **Two newly located roles.** L1.6, the second most important head (−19 points of agreement when
   ablated), is an *opponent-king tracker*: content-driven, lift 11 on the opponent's king.
   L1.7 attends to its own square (59%). A2 dissects both.
5. **Specialists by position type are weak.** No head is needed only for one kind of position. The largest
   ratios of a stratum's KL to the head's overall KL: L6.7 for moves that give check (0.10 vs 0.04), L1.5 for
   endgames (0.086 vs 0.030), L13.5 for captures (0.038 vs 0.024).
6. **What heads write is readable, but mostly at board level.** Against a board-only probe (the piece on the
   square plus which square it is; `atlas_probe_baselines.json`), head outputs add information for
   - "attacked by the opponent" / "defended" (board-only AUC 0.80; best heads L2.4, L1.2, L4.6 ≥ 0.995);
   - "side to move in check" (board-only 0.72; best L2.7 1.00, L2.4 0.995);
   - the to-square of Stockfish's move (board-only 0.77; best L11.5 0.93, L4.6 0.85, L13.5 0.85).
   They add **nothing** for the from-square (board-only 0.96 = best head) and material (piece counts give R² 1.00).
7. **Direct logit attribution is near zero for all but the last layers**, as expected from a residual stream
   that grows ~20× from layer 1 to 13: what a head writes early reaches the output only through later
   layers. In the last layer the first-order attribution comes out negative for every head (L13.4 −0.63,
   L13.7 −0.55, L13.5 −0.49 logits on the chosen move relative to the average legal move). **This is an
   artefact of linearising through the final norm.** Measured exactly in A7 (real output vs mean), every
   last-layer head *raises* the chosen move relative to the average legal move (L13.4 +0.99, L13.5 +0.52,
   L13.8 +0.28) and lowers the policy's entropy. Treat the "DLA" columns of `atlas_n9.md` as unreliable for
   the last layer.

## Method (per head)

| Measure | Definition |
|---|---|
| Entropy, own square, distance | Mean over own-piece queries; distance = expected king distance to the attended square |
| Relation share / chance | Attention on squares in each of the 10 relations of `pt/relations.py` vs the share under uniform attention |
| Key-kind lift | Attention on squares holding each of 13 kinds of piece / that kind's share of squares |
| Told vs learned | Total-variation distance from the real attention to softmax(position table + relation input) and to softmax(content); share of the logits' across-key variance carried by each part |
| Writes | Head write norm / residual norm after that layer's attention; first-order DLA to the network's top move (gradient of its logit at the final residual · head write), split into from-square, to-square, other squares; "selectivity" = DLA to the top move minus DLA to the average legal move |
| Output probes | Ridge on the head's output (32 dims) per square, AUC; per position (output averaged over squares): in check (AUC), material (R²) |
| Ablation | Mean ablation (head output → its mean over 1,000 dev positions and all squares); Δ agreement with Stockfish, Δ cross-entropy, KL(unablated ‖ ablated), share of positions whose top move changes; KL by stratum (Stockfish's best move is a capture 188 / quiet 738 / gives check 96; side to move in check 82; endgame = ≤13 points of non-pawn material 257) |

**Role rules** (fixed before running, `tools/head_atlas.role`): *self* if ≥40% on own square; *reads R* if
≥30% on relation R at ≥4× chance; *tracks K* if lift ≥6 and share ≥10% on piece kind K; *offset* for the
knight / own-file-behind / diagonal-neighbour offsets at ≥30% and ≥4×; *diffuse* if entropy ≥90% of
ln 64; otherwise *distributed*. "(told)" when the biases-only pattern is closer to the real one than the
content-only pattern; "CRITICAL" when ablation changes the top move in ≥10% of positions.
Result: 55 "reads", 6 "tracks", 1 "self", 2 "diffuse", 40 "distributed".

## Roles by layer (selected)

| Layer | Heads with a role (the rest distributed) |
|---|---|
| 1 | **L1.7 self 59%**; **L1.6 opponent king** (learned); L1.3 clear rank/file 63% (told) |
| 2 | L2.1 attacks 66%, L2.3 knight 58%, L2.5 rank/file 53%, L2.8 diagonal 50% (all told); L2.4 diffuse but its output is the best attacked/defended/in-check readout |
| 3 | **L3.1 opponent queen** (learned, lift 17.6); L3.3/3.7 rank/file, L3.4 diagonal, L3.6 king, L3.8 attacks (told) |
| 4–6 | Mostly geometry readers (told): 4.1 king 73%, 4.5 diagonal 81%, 5.5 diagonal 75%, 5.8 rank/file 78%, 6.4 knight 71% |
| 7 | **L7.1 own bishops** (learned); 7.3 diagonal, 7.5 king, 7.8 knight (told) |
| 8–10 | Geometry readers; 9.5 attacks 71%; 10.3 king 79%, 10.5 rank/file 75% |
| 11 | **L11.2 own king**, **L11.7 own queen** (learned); L11.5 distributed but its output is the best to-square readout (0.93) |
| 12 | 12.2 rank/file 86% (told), three attack readers |
| 13 | **L13.5 own queen** (learned); 13.1 knight, 13.3 rank/file, 13.8 diagonal (told); 13.2, 13.4 content-driven, distributed |

## Caveats

- Mean ablation can understate a head's role when other heads compensate (the later layers are very
  redundant), and can overstate it when the mean is off-distribution. A2 compares mean ablation with
  resampling and with conditional means for the two key layer-1 heads.
- "Told" is about where the attention pattern comes from, not about what the head computes with it: the
  values are content in every head.
- Attention share on a relation does not separate "clear line" from "same rank/file": the position table
  alone can produce much of a rank/file pattern without any notion of blocking.
- A single top-move change can come from near-ties. The 0.7% floor and 5% median are the reference, and
  KL is the steadier measure.
- One model, one dataset (Lichess positions), 1,000 positions for patterns and ablations: differences
  between heads below ~1–2 points of agreement are within noise.
