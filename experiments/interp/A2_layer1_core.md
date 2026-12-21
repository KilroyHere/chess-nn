# A2. The layer-1 core: L1.7 and L1.6

**Question.** Mean-ablating layer-1 head 7 costs 36 points of agreement with Stockfish and head 6 costs 19
(REPORT.md); no head in layers 2–13 costs more than 2.6. What do these two heads compute, and why does
everything downstream depend on them?

**Short answer.** They are, in effect, a second piece-square embedding table at the scale of the residual
stream. Their output on a square is almost entirely a function of which piece stands on that square
(99.6% of L1.7's write variance, 88% of L1.6's). Replacing each head's output with a fixed lookup table
(its average for that square and that piece) leaves the network intact: agreement 56.0% / 56.6% vs
56.5%. The board context these heads attend to, including the opponent's king for L1.6, is not needed.
Everything downstream depends on them because the real embedding is tiny (norm ~45) next to what layer 1
writes (norm ~70,000). These two heads carry most of the "which piece is here" signal at that scale, and
that signal is read diffusely by nearly every later head, not by one consumer.

Code: `tools/l1_core.py` (output `l1core_n9.json`), `tools/l1_extra.py`. 1,000 `test` positions for
scoring, 2,000 `dev` positions for means and probes (fixed splits, `tools/hooked.splits`).

## 1. What would a context-free table do? (output substitutes)

| Substitute for the head's output | L1.7 agreement | L1.7 KL | L1.6 agreement | L1.6 KL |
|---|---|---|---|---|
| none (intact) | 56.5% | 0 | 56.5% | 0 |
| zero | 17.5% | 1.56 | 30.3% | 0.95 |
| mean over positions and squares (mean ablation) | 20.0% | 1.57 | 37.1% | 0.83 |
| mean at that square | 20.6% | 1.47 | 39.9% | 0.72 |
| **mean given the square and the piece on it** | **56.0%** | **0.028** | **56.6%** | **0.006** |
| the same head's output from another position | 13.1% | 1.86 | 24.1% | 1.51 |

KL is from the intact policy, averaged over positions. Top-move changes for the lookup: 2.3% (L1.7) and 2.6%
(L1.6); the noise floor of a harmless ablation (A1) is 0.7–5%. Both heads replaced by their lookups at once:
56.4%, KL 0.041. Both mean-ablated: 16.1%.

So what matters is the piece on the square. Knowing the square alone recovers nothing, and output from a real
but different board is worse than the mean.

## 2. How much of each layer-1 head is a lookup?

| Head | Write variance explained by (square, piece) | Write RMS | RMS of the (square, piece) part | Ablation KL (A1) |
|---|---|---|---|---|
| L1.7 | **99.6%** | 16,533 | **9,825** | 1.57 |
| L1.6 | 88.3% | 13,276 | 4,519 | 0.83 |
| L1.8 | 86.5% | 11,415 | 3,758 | 0.05 |
| L1.3 | 72.5% | 9,975 | 4,882 | 0.13 |
| L1.4 | 65.2% | 18,600 | 2,788 | 0.01 |
| L1.1 | 50.4% | 11,806 | 3,287 | 0.05 |
| L1.2 | 29.6% | 15,064 | 4,283 | 0.09 |
| L1.5 | 11.6% | 27,277 | 1,670 | 0.03 |

L1.7 writes by far the largest piece-dependent signal, about twice any other head. Write size alone does not
explain importance: L1.5 writes the most and is nearly harmless to ablate, but only 12% of its write
depends on the local piece. The embedding itself (piece + square + castling/ep, norm 45) is 0.01% of the
residual stream after layer-1 attention (norm 70,084).

**Why a self-attending head and an opponent-king tracker both end up as lookups.** L1.7 puts 59% of its
attention on its own square, so its output is close to a projection of that square's own token. L1.6 puts
its attention on the opponent's king, whose value vector is nearly the same in every position. Its output
is then close to "how much this query attends to the king" times a fixed vector, and that weight is set by
the query's own piece and square. The attention pattern reads as "tracks the opponent's king". What the
network uses is a function of the local piece. This is a warning against reading roles from attention
patterns alone.

## 3. Is the information lost, or just moved?

Linear probes on the residual after layer 1 (ridge on 1,500 dev positions, scored on 500 test positions):

| Residual after layer 1 | Piece on the square (13-way accuracy) | Attacked by opponent (AUC) | Defended (AUC) |
|---|---|---|---|
| intact | 100.0% | 1.000 | 1.000 |
| L1.7 mean-ablated | 95.0% | 1.000 | 1.000 |
| L1.6 mean-ablated | 99.9% | 1.000 | 1.000 |
| both mean-ablated | 92.0% | 1.000 | 1.000 |

The piece is still mostly decodable after ablation, because the other heads also carry some of it. The
threat map is untouched: it comes from the relation input. A probe fitted to the ablated stream can find
the remaining signal. The network's later layers were trained on the intact stream and expect it in
L1.7's direction and at L1.7's scale.

## 4. Who reads them?

- **By weights, no one in particular.** We computed composition scores between the head's write and each
  later head's query, key and value maps, and each MLP's input (Elhage et al. 2021; norm gains folded in).
  The largest score is 0.087 (L1.7 → value of L4.6), against 0.063 for a random write of the same shape.
  For L1.6 the largest is 0.069.
- **By effect, almost everyone.** Mean-ablating L1.7 changes the attention of the median later head by
  total variation 0.30 (own-piece queries). The largest changes are L11.8 0.78, L13.2 0.62, L7.6 0.55 and
  L13.1 0.53. For L1.6 the median is 0.14, the largest L11.8 0.68 and L12.4 0.51.
- **Where they are needed.** The mean-ablation of L1.7 can be applied on chosen squares only:

| Squares where L1.7's output is mean-ablated | KL | Squares per position |
|---|---|---|
| the top move's from-square | 0.81 | 1 |
| the top move's to-square | 0.25 | 1 |
| other own pieces | 1.03 | ~14 |
| opponent pieces | 1.11 | ~15 |
| empty squares | 0.03 | ~33 |

  For L1.6: opponent pieces 0.61, to-square 0.22, from-square 0.07, other own 0.09, empty 0.001. L1.7
  matters on every occupied square; L1.6 matters mainly on the opponent's pieces.

## Conclusion

The "most important head in the network" is mostly infrastructure: it turns the small learned embedding into
a large, position-independent piece-square code that everything downstream reads. The strongest evidence is
that a fixed lookup table replaces either head, or both, at a cost of 0.5 points of agreement. A likely
cause, which this experiment does not show: the embeddings stay small under AdamW while the block weights
(trained with Muon) grow large, so the first layer re-embeds the board at the scale where the rest of the
network works. For Phase B, L1.7 and L1.6 should not be cited as "reasons" for a move. They encode "what
piece is where", like the input.

## Caveats

- The lookup is fit on the same distribution (Lichess positions). Rare (square, piece) pairs fall back to the
  square mean; none of the 1,000 test positions exposed a problem (KL 0.03).
- The "why" in the conclusion (optimiser-driven scale mismatch) is a hypothesis. A direct test would be to
  scale the embedding up and see whether the network still needs the heads. That needs retraining and was
  not done.
- Composition scores are a weight-only view and ignore the nonlinearity of RMSNorm; the causal attention
  changes are the stronger evidence.
