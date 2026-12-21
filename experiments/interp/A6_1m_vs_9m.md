# A6. The 1M model next to the 9M model

`weights/l1long_d14_ema` (981,889 parameters; 14 layers × width 80, 8 heads of 10 dims) against
`weights/n9_full_ema` (8.66M; 13 × 256, 8 heads of 32 dims). Both use the same relation input and position
table, no GAB, and both were distilled from the same 4M teacher. The 9M also has a win/draw/loss value head.

Code: `tools/compare_models.py` (`compare_1m_9m.json`), `tools/head_atlas.py` on the 1M (`atlas_l1long.md/.json`),
`tools/queen_head.py` on the 1M's last-layer queen head (`queen_l1long_L14.5.json`).
Same fixed splits as A1–A5.

## Summary

**Shared:**
1. **Layer-1 re-embedding.** Every layer-1 head in both models can be replaced by a (square, piece) lookup
   table at little cost. In the 1M the importance is spread over five heads; in the 9M two carry it.
2. **Told relations do most of the attention.** About two thirds of heads in both models (1M 73 of 112,
   9M 69 of 104) have attention patterns closer to the biases alone than to content alone. Both lose most of
   their play without the relation input (agreement 1M 53.5% → 13.1%, 9M 56.5% → 16.9%).
3. **Learned piece trackers in the same places.** Each model has an opponent-queen tracker in layer 3
   (1M L3.5, lift 21; 9M L3.1, lift 18) and an own-queen head in the last layer that is a
   **queen-in-danger** head in both: 49% vs 10% attention when the queen is attacked vs safe; swapping in an
   attacked queen's key raises attention on a safe queen to 46% (1M) / 44% (9M). In both it raises queen
   moves (+0.22 / +0.26 logits relative to the average move) and its ablation matters most when the queen is
   attacked (KL 0.069 vs 0.015 overall in the 1M; 0.094 vs 0.022 in the 9M).
4. **The same threat map.** Linear probes for attacked, defended and in-check reach ~1.00 from layer 1 in
   both and decay slightly in the last layers.
5. **Similar representations.** Linear CKA between the residual streams on the same positions is
   0.77–0.85 for most matched layers. The two choose the same move in 86% of positions.

**Different:**
1. **The 9M decides earlier.** With a tuned lens, half of the final moves are already the top move by
   layer 6 of 13 (46% of the depth) in the 9M, against layer 10–11 of 14 (≈ 75%) in the 1M.
2. **The 1M leans harder on single heads.** Total ablation KL in layer 1: 1M 5.98, 9M 2.75. In later layers
   the 1M's heads matter about twice as much per head (layer sums 0.09–0.31 vs 0.04–0.16).
3. **The 1M has many diffuse heads.** 22 heads have entropy ≥ 90% of uniform, against 2 in the 9M: with 10
   dimensions per head, content attention is flatter.
4. **The 9M has more learned trackers:** opponent king at L1.6 (a lookup in effect, A2), own bishops L7.1,
   own king L11.2, a second own-queen head L11.7. The 1M has an own-king tracker at L1.8 (lift 17.9), which
   its layer-1 lookup test also reduces to a lookup.

## Numbers

**Bias removal** (agreement with Stockfish's best move, 1,000 `test` positions):

| Model | Intact | No position table | No relation input | Neither |
|---|---|---|---|---|
| 9M | 56.5% | 33.3% | 16.9% | 11.9% |
| 1M | 53.5% | 26.1% | 13.1% | 15.7% |

**Layer-1 heads:** mean ablation KL → lookup-substitute KL (A2's test).

| Head | 9M | 1M |
|---|---|---|
| L1.1 | 0.046 → 0.023 | **1.701** → 0.039 |
| L1.2 | 0.089 → 0.092 | **1.162** → 0.014 |
| L1.3 | 0.131 → 0.027 | 0.190 → 0.030 |
| L1.4 | 0.014 → 0.003 | 0.516 → 0.054 |
| L1.5 | 0.030 → 0.031 | 0.033 → 0.019 |
| L1.6 | **0.835** → 0.001 | **0.811** → 0.054 |
| L1.7 | **1.568** → 0.021 | 0.476 → 0.087 |
| L1.8 | 0.045 → 0.003 | **1.099** → 0.020 |

**Lens:** share of positions whose final top move is already the top move at each layer (tuned lens).

| Layer | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 9M | 30% | 38% | 40% | 46% | 48% | **50%** | 53% | 59% | 66% | 71% | 75% | 80% | 100% | |
| 1M | 27% | 28% | 30% | 36% | 34% | 37% | 40% | 42% | 45% | 48% | **55%** | 59% | 68% | 100% |

**Probes on the residual** (to-square of Stockfish's move, AUC; board-only baseline 0.77): 9M peaks at
0.98 (layers 11–12), 1M at 0.97 (layers 12–13). Piece identity, attacked, defended and in-check probes
are ≥ 0.97 at every layer after the embedding in both (`compare_1m_9m.json`).

**CKA** (rows 9M layers 0–13, columns 1M layers 0–14; `compare_1m_9m.json`). The best-matching 1M layer for
each 9M layer: 0, 0, 2, 4, 6, 6, 9, 9, 10, 10, 10, 12, 13, 14. The correspondence is monotone. The 1M uses
relatively more of its depth to reach what the 9M has by its middle layers, matching the lens. The 1M's last
layer matches the 9M's last layer at 0.67 and nothing else above 0.38: the final layers are where the two
differ most.

## Caveats

- 1,000 positions; the agreement difference between the models (3 points) is within ±3 at 95%.
- CKA on 250 positions × 64 squares, centred, not standardised: dimensions with large variance dominate.
- The 1M's "top move changes" rate is higher for harmless ablations than the 9M's (flatter policy), so the
  atlas's CRITICAL tag fires for many 1M heads with small KL; compare KL across models, not that tag.
