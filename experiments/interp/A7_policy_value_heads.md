# A7. The policy and value heads

Code: `tools/policy_value.py` (`heads_n9.json`); 1,000 `test` positions (300 for the piece-deletion and
attribution parts).

## Policy head

The head scores a move as `pq(x_from) · pk(x_to) / √32` over the final-normed square vectors (`pt/model.py`).

1. **It knows nothing about legality; the mask does all of it.** Without the legal-move mask, the softmax
   over all 4,096 from-to slots puts on average **0.8%** of its mass on legal moves (minimum 0.006%).
   Training normalised over legal moves only, so illegal slots were never pushed down. Any interpretation of
   "what the policy prefers" must look only at legal moves.
2. **Over legal moves, the bilinear form behaves almost additively.** Per position, fitting the legal-move
   logits with a "which piece moves" term plus a "where to" term, a(from) + b(to), explains **97%** of
   their variance (median R² 0.984). The interaction the bilinear form could add is small on legal moves.
   This fits A5, where the decision collects on the to-square.
3. **Low rank.** Of the 32 dimensions, 8 carry 90% of the variance of the from-side vectors (own pieces)
   and 11 of the to-side vectors (all squares).
4. **The last-layer heads sharpen the policy.** Exact effect of each last-layer head (real output vs its
   mean):

| Head | Chosen move vs average legal move (logits) | Top-1 vs top-2 margin | Policy entropy |
|---|---|---|---|
| L13.4 | **+0.99** | +0.12 | −0.13 |
| L13.5 (queen in danger, A4) | +0.52 | +0.08 | −0.05 |
| L13.8 | +0.28 | +0.04 | −0.04 |
| L13.6 | +0.22 | +0.00 | −0.00 |
| L13.3 | +0.19 | +0.02 | −0.02 |
| L13.1 | +0.18 | +0.02 | −0.02 |
| L13.7 | +0.05 | +0.01 | −0.00 |
| L13.2 | +0.05 | −0.00 | −0.00 |

   Every last-layer head raises the move the network ends up playing and lowers the entropy. This corrects
   the first-order attribution in A1, which came out negative because of the final norm's rescaling.
   L13.4, a content-driven head with no assigned role in A1, is the strongest sharpener.

## Value head

The value head maps each normed square vector to 8 numbers, mixes all 64 × 8 into 64 hidden units, and
outputs win/draw/loss (the expected-score logit is used here).

1. **It matches Stockfish closely.** Expected score vs the validation file's Stockfish win probability:
   Pearson r **0.973**, mean absolute error **0.031**. It is calibrated in every decile: e.g. network
   0.47 / Stockfish 0.47 in the 0.4–0.5 bin, 0.85 / 0.89 in 0.8–0.9, 0.98 / 0.99 in 0.9–1.0. A3 shows
   where this breaks: positions right after the network's own mistakes, where it underrates the opponent by
   6–9 points.
2. **Its piece values.** We delete one non-king piece at a time from 300 positions and record the drop in
   the value logit (median; the logit does not saturate like the expected score):

| Piece | Own, opening/middlegame | Own, endgame | Opponent, opening/middlegame | Opponent, endgame |
|---|---|---|---|---|
| pawn | 0.42 (n 1,307) | 0.73 (170) | 0.46 (1,323) | 0.77 (170) |
| knight | 1.51 (288) | 3.40 (14) | 1.58 (280) | 2.45 (9) |
| bishop | 1.64 (313) | 3.68 (30) | 1.71 (321) | 4.11 (26) |
| rook | 1.90 (189) | 5.57 (34) | 1.90 (199) | 6.98 (20) |
| queen | 2.78 (182) | 8.55 (6) | 2.99 (178) | 7.46 (1) |

   **Opening/middlegame ratios to a pawn:** knight 3.6, bishop 3.9, rook 4.5, queen 6.8. Knight and bishop
   are close to the classical 3/3 with the bishop slightly ahead; rook and queen come out below 5/9.

   **Why rook and queen come out low.** In won or lost positions, losing a big piece moves the logit less
   than in balanced ones, and heavy pieces are more often deleted from already-decided positions. The values
   are symmetric between own and opponent pieces. In endgames every piece is worth 1.7–3× more in logit
   terms: fewer pieces, so each is more decisive.
3. **Which squares it reads.** Gradient × input of the value logit on the normed square vectors (zero
   baseline), by square content:
   - **Pawns near promotion stand out.** An opponent pawn on our second rank (one step from promoting) is
     the most negative square of all (mean −0.156, mean |·| 0.29). Our own pawn on the sixth rank is the
     most positive (+0.083). Pawns elsewhere are near zero.
   - **Other squares:** the opponent's queen (−0.016), our king, our queen and empty squares
     (+0.014–0.015) are the next largest. Most per-square attributions are small; the value is spread over
     the board.

## Caveats

- **Gradient × input** is a first-order attribution with an arbitrary (zero) baseline. The piece-deletion
  values are the more interpretable measure, but a deletion can leave a position Lichess play would never
  reach (e.g. removing a pinned piece).
- **Endgame queen and knight cells** rest on 1–14 deletions.
- **Logit units** measure the network's own value scale. Converting them to pawns assumes the logit is
  linear in material, which it is not near decided positions.
