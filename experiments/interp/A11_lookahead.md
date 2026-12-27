# A11. Look-ahead: does the network represent moves beyond the one it is choosing?

**Question.** A3 found that after a mistake the network, playing the opponent, finds the refutation. When it
chooses its *first* move, does it represent what comes next: the opponent's reply (M2) and its own follow-up
(M3)? We follow Jenner et al. (2024), who found learned look-ahead in Leela.

*Overturned 2026-12-27 by [A14](A14_reply_test.md): when the reply decides whether the move is good, the network does use it.*

**Answer.** Yes for our own follow-up, in both models. Partly for the opponent's reply.
1. **Our follow-up square is represented, including when it is empty now.** For solutions of at least three
   moves, a linear probe finds the exact square our second move lands on (among 64), restricted to squares
   no earlier move touches:
   - **All such squares:** 52% top-1 at layer 11–12. The bare board gives 17%, the square prior 4%, and a
     genuinely random network 17–19% at every layer.
   - **Squares empty now (545 test puzzles):** **40%**, against **0%** from the board and from the random
     network.
   - Only a third of those follow-ups are made by the piece that moves first.
2. **The network uses it to choose the first move.** Replacing the residual at the follow-up square with
   its average for that square and piece erases the position-specific information there. That lowers the
   first move's log-probability by up to **0.49** (layer 7); the same operation on a matched square holding
   the same kind of piece lowers it by 0.00–0.02.
   - The target beats the control in 81–85% of positions at layers 2–10.
   - On empty follow-up squares the drop is up to 0.41 (n 339).
   - The effect peaks in layers 4–8 and is gone by layer 12: the information has moved to the first move's
     to-square, where A5 finds decisions collect.
3. **The opponent's reply square is readable; this test found no use of it (wrong in general, see A14).** It is readable at 48–51% (non-recaptures; board
   features alone 13%). Erasing that square makes the first move slightly *more* likely (−0.02 to −0.08) and
   loses to the control in ~70% of positions. The reply's piece is also more readable than from the board
   alone (63% vs 40%), and its causal effect is small (≤ 0.17).
4. **The 1M model has the same mechanism, weaker on the readout:** follow-up square 43% (vs 52%), the same
   causal profile (up to 0.47 at layers 6–7), reply square 44% and not used.

This qualifies A3's reading. The network does look ahead to its own follow-up and uses that when choosing.
What it represents about the opponent's reply is not used to choose its move. The one-pass weakness is
specifically the reply, which is where Dubray's "underweights the opponent's reply" lands.

Code: `tools/lookahead_probe.py` (`lookahead_n9.json`, `lookahead_l1long.json`), `tools/lookahead_followup.py`
(`lookahead_followup_n9.json`).

## Data and method

- **Positions.** DeepMind puzzles whose solution has at least three moves after the setup move (M1 ours,
  M2 the opponent's reply, M3 ours) and whose first move the 9M finds: 7,137 puzzles. The puzzle `dev`
  split trains probes (1,500), `test` scores them (1,000). The 1M uses the same positions.
- **Squares** are in the side-to-move frame. "New square" excludes M3 targets equal to M1's or M2's from- or
  to-square (686 test items); "not a recapture" excludes M2 to = M1 to.
- **Probes.** Per layer, a linear score per square (w · standardised residual + per-square bias), softmax
  over 64 squares, cross-entropy; top-1 on test.
- **Baselines.**
  - Square prior (bias only).
  - Board features: piece one-hot plus counts of each told relation from and to the square.
  - A random network. pt/model.py initialises every block's output projection to zero, so a fresh model
    *is* its embedding; the "random-init" rows of `lookahead_n9.json` therefore equal the embedding. The
    follow-up uses a genuinely random network, with output projections at PyTorch's default init.
- **Causal test.** Replace the residual at the square after layer *l* with its mean for that (square, piece)
  over 1,000 validation positions, and measure the drop in log p(M1). The control is a random square, not
  among the solution's squares, holding the same kind of piece (or empty). Positions without such a square
  are skipped.

## Results (9M)

**Probe top-1 accuracy** (test puzzles; best layer in bold):

| Target | n test | Square prior | Board features | Embedding | Random network | L4 | L8 | L12 |
|---|---|---|---|---|---|---|---|---|
| M1 to (sanity) | 1,000 | 6% | 14% | 10% | — | 73% | 85% | **97%** |
| M2 from (reply's piece) | 1,000 | 11% | 40% | 40% | — | 56% | **63%** | 63% |
| M2 to, not a recapture | 694 | 6% | 13% | 9% | — | 39% | **51%** | 50% |
| M3 to, a new square | 686 | 4% | 17% | 17% | 17–19% | 36% | 47% | **51%** |
| … empty now | 545 (of 1,000)* | — | — | 0% | 0% | 21% | 34% | **40%** |
| … holding an opponent piece | 455* | — | — | 38% | 38–41% | 54% | 66% | **66%** |

\* The follow-up run scores all 1,000 test puzzles with a new-square target (more than in the first run,
which capped eligible items before filtering). No follow-up square holds an own piece.

Top-3 accuracy at the last layers: M3 new square 70–74%, M2 to (non-recapture) 71–77%.

**Causal: drop in log p(M1)** when the square's residual is erased after layer *l*, target / matched control:

| After layer | 1 | 2 | 4 | 6 | 7 | 8 | 10 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|
| M1 to-square (sanity), n 338 | 0.20 / 0.00 | 0.54 / 0.00 | 1.21 / 0.00 | 1.86 / 0.00 | 2.03 / 0.00 | 2.40 / 0.00 | 3.01 / 0.00 | 3.51 / 0.00 | 4.04 / −0.01 |
| **M3 to, new square, n 452** | 0.08 / 0.00 | 0.16 / 0.00 | 0.36 / 0.00 | 0.45 / 0.00 | **0.49 / 0.00** | 0.37 / 0.00 | 0.21 / 0.00 | −0.01 / 0.00 | −0.04 / 0.00 |
| … empty now, n 339 | 0.08 / 0.00 | 0.17 / 0.00 | 0.33 / 0.00 | 0.37 / 0.00 | **0.41 / 0.00** | 0.30 / 0.00 | 0.17 / 0.00 | −0.02 / 0.00 | −0.04 / 0.00 |
| … opponent piece, n 113 | 0.06 / 0.00 | 0.15 / 0.00 | 0.45 / 0.00 | 0.71 / 0.00 | **0.75 / 0.00** | 0.58 / 0.00 | 0.35 / 0.00 | 0.01 / 0.00 | −0.03 / 0.00 |
| M2 from (reply's piece), n 91 | 0.01 / 0.00 | 0.08 / 0.01 | 0.17 / 0.03 | 0.08 / 0.01 | 0.06 / 0.01 | 0.05 / 0.00 | 0.01 / −0.01 | −0.01 / −0.01 | — |
| M2 to, not a recapture, n 276 | −0.02 / 0.00 | −0.02 / 0.00 | −0.05 / 0.00 | −0.06 / 0.00 | −0.05 / 0.00 | −0.04 / 0.00 | −0.02 / 0.00 | 0.00 / 0.00 | — |

(Columns are 1-based layers; the M2 rows from the first run have 13 entries offset by one, see the JSON.)
Share of positions where the target drop exceeds the control drop, M3 new square: 73–83% at layers 1–11;
empty targets 72–85%.

**How much of M3 is "the moved piece's next square"?** Among new-square follow-ups (all test puzzles),
44% are made by the piece that moved in M1, and 47% land on a square that piece attacks right after M1.
For empty follow-up squares: 33% and 39%. Most of the represented follow-ups are not simply where the moved
piece goes next.

## 1M model (same positions; `lookahead_l1long.json`)

| | 1M best layer | 9M best layer |
|---|---|---|
| M1 to (sanity) | 92% | 97% |
| M2 to, not a recapture | 44% | 51% |
| M3 to, new square | 43% | 52% |
| Causal, M3 new square (peak drop) | 0.47 (layers 6–7) | 0.49 (layer 7) |
| Causal, M2 to (non-recapture) | −0.01 to −0.08 | −0.02 to −0.07 |

## Caveats

- **Selection.** Puzzles the 9M solves, with forcing lines; look-ahead in quiet positions is not measured.
  The 1M is tested on the 9M's set.
- **Probes show readability, not use.** The causal test supplies the use. Erasing a square's context can
  also remove information about the present board around that square: the matched control (same piece kind,
  random square) and the empty-square subset are the guards against that.
- **"Opponent reply not used"** rests on this test only. The reply could be used through other squares, for
  example the first move's to-square, which A5 shows carries the decision.
- **Rows from two runs.** The probe numbers for empty / opponent-piece follow-ups come from a separate run
  with its own probe fits; the overall "new square" accuracy agrees between runs (51–52%).
