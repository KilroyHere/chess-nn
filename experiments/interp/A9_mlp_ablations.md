# A9. The MLPs, layer by layer

**Question.** A1–A8 studied attention and the residual stream. What do the MLPs contribute, and where?

**Answer.** Three kinds of MLP:
1. **Layer 1's MLP is part of the re-embedding** (A2). A (square, piece) lookup table replaces it (KL
   0.06, against 0.45 for mean ablation).
2. **Layers 2–12 each matter a little, and not as lookups.** Mean-ablating any one costs KL 0.03–0.07 and
   1–4 points of agreement. A lookup table does no better than the mean, so these MLPs compute from the
   board context, but each is individually redundant.
3. **The last MLP (layer 13) makes the final call.**
   - Its output is more than half of the final residual stream (norm 1.02M of 1.86M).
   - Mean-ablating it costs KL 0.40 and 6.3 points of agreement, and changes the top move in 26% of
     positions.
   - It is also the component most responsible for dropping found moves (A10): removed, it fixes 29% of all
     puzzle first-move failures while breaking 4% of successes.

The 1M model has the same three-part structure. Its last MLP is the largest single factor (KL 0.47, −14
points).

Code: `tools/mlp_ablation.py`. Results: `mlp_n9.json`, `mlp_l1long.json`. 1,000 `test` positions; means
from 1,000 `dev` positions; 300 puzzle failures and 300 successes from the puzzle `test` split (A3 catalogue).

## 9M: ablating each layer's MLP and attention

KL from the intact policy (mean ablation), lookup substitute in brackets; agreement with Stockfish after
mean ablation (intact 56.5%).

| Layer | MLP output norm | Attention output norm | MLP: KL (lookup) | MLP: agreement | MLP: top move changes | Attention: KL (lookup) | Attention: agreement |
|---|---|---|---|---|---|---|---|
| 1 | 12K | 70K | 0.453 (**0.061**) | 42.9% | 39% | 1.774 (0.321) | 15.6% |
| 2 | 11K | 61K | 0.060 (0.042) | 53.1% | 16% | 0.190 (0.173) | 48.7% |
| 3 | 14K | 28K | 0.049 (0.037) | 51.7% | 16% | 0.175 (0.158) | 49.3% |
| 4 | 17K | 31K | 0.043 (0.033) | 53.0% | 14% | 0.097 (0.082) | 51.4% |
| 5 | 21K | 25K | 0.050 (0.037) | 53.4% | 14% | 0.098 (0.097) | 50.5% |
| 6 | 29K | 35K | 0.049 (0.040) | 54.4% | 15% | 0.115 (0.105) | 50.8% |
| 7 | 35K | 42K | 0.045 (0.040) | 54.0% | 13% | 0.075 (0.074) | 53.2% |
| 8 | 45K | 50K | 0.048 (0.039) | 53.4% | 14% | 0.072 (0.068) | 52.7% |
| 9 | 56K | 57K | 0.038 (0.034) | 54.1% | 12% | 0.081 (0.080) | 53.6% |
| 10 | 70K | 78K | 0.038 (0.031) | 53.2% | 12% | 0.108 (0.101) | 53.3% |
| 11 | 108K | 94K | 0.041 (0.034) | 54.6% | 11% | 0.056 (0.049) | 55.0% |
| 12 | 181K | 141K | 0.068 (0.041) | 53.7% | 10% | 0.056 (0.050) | 53.8% |
| **13** | **1,020K** | 674K | **0.397** (0.334) | **50.2%** | **26%** | 0.118 (0.102) | 53.3% |

The residual stream after each layer has norm 75K (L1) rising to 1,864K (L13). From layer 11 on, the MLPs
write more than the attention.

**By position type** (mean-ablation KL): the last MLP matters most for quiet moves (0.44) and captures
(0.29), and least when the side to move is in check (0.04: few legal moves). The layer-1 MLP matters most
for moves that give check (0.81).

**On puzzles** (300 failures, 300 successes): removing a middle MLP (layers 2–12) fixes 11–17% of failures
and breaks 2–7% of successes. That is about what any single perturbation does to these near-tied decisions
(A10's random control). Removing the last MLP fixes 29% and breaks 4%, the largest fix for the smallest
damage of any layer.

## 1M model

Same structure:
- **Layer 1:** its MLP is a lookup (KL 0.85 → 0.11 with the lookup).
- **Layers 2–13:** cost KL 0.10–0.21 each, about three times the 9M's per-layer cost (the 1M is less
  redundant, as in A6).
- **Layer 14:** the last MLP is the largest (KL 0.47, agreement 53.5% → 39.4%).

The puzzle part used the 9M's failure catalogue (the 1M already solves 16% of those), so it is not
interpreted.

## Caveats

- **Off-distribution substitutes.** Mean ablation can push a layer's input off its usual distribution.
  Zero ablation agrees except where noted in `mlp_n9.json` (layer-2 attention: zero KL 0.92 vs mean 0.19).
- **One layer at a time.** No interactions between layers were tested here.
