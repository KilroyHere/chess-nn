# A4. The queen head (L13.5), end to end

*Widened 2026-12-27 by [A16](A16_reply_circuit.md): in reply cases this head also carries the threat to our other pieces, not only the queen.*

**Summary.** Last-layer head 5 is better described as a **"my queen is in danger" head** than as a queen
tracker:
- **Attention.** It sends 50% of its attention to the own queen when an opponent piece attacks the queen,
  and 10% when the queen is safe (uniform: 1.6%).
- **Key side.** "Attacked" is carried by the queen's own key. The queen's residual at layer 13 encodes
  whether it is attacked, and the head's content match reads that.
- **Writes.** It raises queen moves relative to other moves (+0.26 logits) and lowers pawn and king moves
  (−0.22).
- **Ablation.** With the queen attacked, ablating it lowers the probability on queen moves from 64% to 58%
  and changes the top move in 11% of positions. With the queen safe it barely matters (KL 0.02). The other
  own-queen head, L11.7, has no comparable effect.

Code: `tools/queen_head.py` (`queen_n9.json`), `tools/queen_redundancy.py` (`queen_redundancy_n9.json`).
Data: first 2,000 `test` positions (1,346 with exactly one own queen, 111 of them with the queen attacked);
the redundancy test uses the first 6,000 `test` positions (326 attacked-queen positions).

## Where it looks

Attention on the own queen's square from own-piece queries:

| Situation | Share |
|---|---|
| all positions with one own queen | 12.9% |
| queen on d1 / off d1 | 8.2% / 17.8% |
| **queen attacked by the opponent / not** | **49.8% / 9.6%** |
| by query: own pawn / knight / bishop / rook / king | 12.5% / 13.6% / 14.7% / 17.0% / 13.5% |
| uniform | 1.6% |

The d1 effect from `REPORT.md` (queen off d1 attracts more) is mostly this: queens that have left d1 are more
often attacked. With no own queen (653 positions) the head spreads its attention (entropy 2.84 vs 3.03 with a
queen): 39% on empty squares, the rest mostly on own pieces (rook 15%, pawn 12%, king 11%).

## Why it looks there

**Logit parts** (logit to the queen's square minus the mean logit over squares): content +2.86, position
table −0.74, relation input −0.03. The match is content: query and key.

**Key-side substitutes.** We recompute the head's attention with only the key at the queen's square
replaced; queries, other keys and the biases stay real.

| Key at the queen's square | Attention on it |
|---|---|
| real residual | 12.9% |
| bare embedding of that square (piece + square, no context) | **55.8%** |
| residual after layer 1 | 18.7% |
| mean residual of the own non-queen pieces | 3.6% |
| an own rook's residual from the same position | 6.5% |
| a queen's residual from another position | 12.8% |

| Key swap | Queen attacked here | Queen safe here |
|---|---|---|
| real key | 49.8% | 9.6% |
| key of an **attacked** queen from another position | 51.0% | **44.4%** |
| key of a **safe** queen from another position | **14.1%** | 9.7% |

**Reading.** The head's query looks for "own queen". The bare queen embedding already matches strongly
(56%). In the deep residual, a safe queen's key is pushed away from that match, and an attacked queen's key
keeps it. Moving an attacked queen's key into a position where the queen is safe makes the head attend as if
the queen were attacked (44% vs 10%), and vice versa (14% vs 50%). The "attacked" information sits in the
queen's own residual by layer 13, consistent with A1/REPORT (threat maps readable from layer 1).

## What it writes

Direct effect on the policy (real output vs its mean; last layer, so exact up to the final norm), as the mean
logit change of legal moves relative to the position's average change:

| Moving piece | Logit change | Moves |
|---|---|---|
| queen | **+0.26** | 11,077 |
| knight | +0.08 | 9,044 |
| bishop | +0.04 | 10,379 |
| rook | −0.02 | 8,664 |
| pawn | −0.22 | 12,340 |
| king | −0.22 | 5,452 |

For non-queen moves, moves to squares the own queen attacks or defends are lowered less than other moves
(−0.04 vs −0.10).

## What ablating it hurts

Mean ablation:

| Positions | n | KL | Agreement with Stockfish before → after | Probability on queen moves before → after | Top move changes |
|---|---|---|---|---|---|
| queen attacked | 326 | 0.102 | 68.1% → 66.3% | 64.4% → 57.7% | 11.3% |
| queen present, safe | 600 | 0.020 | 57.8% → 57.0% | 15.1% → 15.4% | 4.8% |
| no own queen (from `queen_n9.json`) | 653 | 0.015 | 53.6% → 53.6% | — | — |

The other own-queen head (L11.7, lift 9.7 in A1) does not share the job: ablating it changes little
(attacked: KL 0.0015, queen-move probability 64.4% → 64.4%). Ablating both is about the same as L13.5 alone
(KL 0.115, queen-move probability 57.3%). L11.7 attends to the queen but its output barely reaches the
policy.

## Caveats

- 326 attacked-queen positions: the agreement change (−1.8 points) is within noise; the shift in queen-move
  probability (−6.7 points) and the KL are the robust effects.
- "Attacked" is any opponent attack on the queen's square (`pt/relations.py`, relation 8), defended or not,
  and including attacks by the king.
- The head's push toward queen moves is about where the probability goes, not about whether the move is good.
  When the queen is attacked, Stockfish's best move moves the queen in many but not all positions.
