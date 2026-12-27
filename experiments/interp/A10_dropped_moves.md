# A10. What drops a move the network had found?

**Question.** In 62% of puzzle first-move failures the tuned lens shows the solution as the network's top
move at some middle layer (A3), and the network then plays something else. Which components take it away,
and what kind of move do they take away?

**Answer.**
1. **It happens throughout, most often late.** The last layer with the solution on top is layer 12 in 28% of these
   failures and layer 11 in 17%, so 45% are lost in the final two layers (median: layer 10). *Corrected 2026-12-27:
   this said "mostly lost in the final one or two layers", which the counts do not support.*
2. **The last-layer MLP is the largest single cause, for moves lost late.** (A12: it fixes 60% of failures lost at the
   last layer but 25% of those lost by layer 9, close to the random control; part of this is built into the selection.)
   - *How it was found.* Attribution patching over all 104 heads and 13 MLPs ranks it first on the `dev`
     half.
   - *Held-out test.* Mean-ablating that one component on the held-out `test` half makes the network play
     the solution in **39%** of these failures. That compares with 14% of failures where the solution was
     never on top, and 16–24% for five random components.
   - *Cost.* Successes stay right in 96.5% of puzzles. On ordinary validation positions agreement with
     Stockfish drops from 56.5% to 50.2%: the same MLP is net useful.
   - *Through which square.* It favours the wrong move mainly through that move's to-square.
3. **It overrides sacrifice-like moves most.**
   - The dropped solutions leave the moved piece en prise (by a simple static test) in 34% of cases,
     against 20% for solutions the network finds; the move played instead is en prise in only 17%.
   - Puzzles tagged "sacrifice" are 18% of dropped failures, against 6.5% of successes.
   - Removing the last MLP fixes 49% of failures whose solution is sacrifice-like and 32% of the others.

   *Superseded 2026-12-27 by [A13](A13_safety_bias.md): on ordinary positions this MLP raises sound sacrifices and lowers unsound ones.
   The "safety prior" reading came from looking at failures and puzzles.*

   The last MLP acts like a learned safety prior that vetoes moves which look like they lose material.
   This is the pattern Sandmann et al. (2025) found in Leela, where late layers override tactical look-ahead
   in favour of safe moves; here it is located in one component.
4. **Adding more components does not help.** Removing the top 3 attributed components fixes 46% but breaks
   7% of successes and costs 14 points of agreement. With the top 10 it fixes 36% and breaks 35%. Apart from
   the last MLP, the attributed components are generic machinery whose removal damages everything.

Code: `tools/dropped_move.py` (`dropped_n9.json`), `tools/dropped_followup.py` (`dropped_followup_n9.json`).
Data: A3's puzzle catalogue (`mistakes_n9_puzzles.csv`): 578 "dropped" failures (289 `dev` / 289 `test`),
349 never-top failures, 1,500 successes; 1,000 validation positions for agreement.

## Method

- **Metric.** LD = logit(R) − logit(W), where R is the solution's first move and W is the move the network
  plays (for successes, W is the runner-up).
- **Attribution patching.** For every component c (104 heads, 13 MLPs), the first-order estimate of
  mean-ablating it is d_c = ∇_{out_c}LD · (mean_c − out_c), summed over squares. d_c > 0 means removing c
  would favour R. Means come from 1,000 `dev` validation positions.
- **Selection and test.** Components are ranked on `dev` dropped failures, then verified with exact mean
  ablation on `test` puzzles and on validation positions.
- **Controls.** Never-top failures, successes, and five random components outside layer 1 (five draws).

## Results

**Ranking on `dev` dropped failures** (mean d; "successes" column: the same estimate on correct puzzles,
where a negative value means removing the component would make the right move win by more):

| Component | Dropped failures | Never-top failures | Successes | Share of dropped positions with d > 0 |
|---|---|---|---|---|
| **L13 MLP** | **+0.27** | +0.30 | −0.01 | 68% |
| L12 MLP | +0.17 | +0.14 | −0.54 | 71% |
| L6.8 | +0.16 | +0.18 | +0.02 | 68% |
| L6 MLP | +0.11 | +0.05 | −0.12 | 61% |
| L1.2 | +0.09 | +0.12 | −0.03 | 55% |
| L11 MLP | +0.09 | +0.13 | −0.31 | 59% |
| L8 MLP | +0.08 | +0.03 | −0.17 | 56% |

Summed by layer, MLPs from layer 6 on push toward the wrong move (L13 +0.27, L12 +0.17, L11 +0.09). The
heads of layers 1–3 and 11 push back toward the solution (−0.13, −0.18, −0.10, −0.11). The most protective
single components are L1.6 (−0.22) and L12.7 (−0.13).

**Where the last MLP acts** (d split by square, `dev` dropped failures): +0.67 through W's to-square,
−0.55 through R's to-square (there it *supports* R), small elsewhere. It supports both candidates at their
destination squares and supports the wrong one more. That fits A5: decisions live on to-squares.

**Exact verification on held-out puzzles:**

| Removed (mean ablation) | Dropped failures now right (`test`, n 289) | Never-top failures now right (n 180) | Successes still right (n 738) | Validation agreement (n 1,000) |
|---|---|---|---|---|
| nothing | 0% | 0% | 100% | 56.5% |
| **L13 MLP** | **38.8%** | 14.4% | **96.5%** | 50.2% |
| top 3 (+ L12 MLP, L6.8) | 46.0% | 14.4% | 93.4% | 42.4% |
| top 5 (+ L6 MLP, L1.2) | 43.3% | 16.1% | 87.1% | 36.3% |
| top 10 | 35.6% | 13.9% | 64.9% | 24.5% |
| 5 random components outside layer 1 (5 draws) | 16–24% | — | 92–97% | — |

**What kind of move is dropped** (all 578 dropped failures vs 1,500 successes; `dropped_followup_n9.json`):

| | Dropped failures | Successes |
|---|---|---|
| solution leaves the moved piece en prise (sacrifice-like) | **34%** | 20% |
| move played instead is en prise | 17% | — |
| solution is a capture | 38% | 40% |
| solution gives check | 46% | 67% |
| theme "sacrifice" | **18%** | 6.5% |
| theme "quietMove" / "defensiveMove" | 9% / 12% | 4% / 6% |
| theme "mateIn1" | 0% | 22% |

| Removing the last MLP | Failures fixed | Successes broken |
|---|---|---|
| solution is sacrifice-like | **49%** (n 194) | 2.6% (n 305) |
| solution is not | 32% (n 384) | 3.5% (n 1,195) |
| solution is a capture | 45% | 2.2% |
| solution is quiet (no capture, no check) | 32% | 7.0% |
| theme "sacrifice" | 46% | 4.1% |

## Reading

The network's middle layers frequently arrive at the tactical answer. The final MLP then shifts the
decision toward moves that do not leave material en prise, which is usually right (it adds ~6 points of
agreement on ordinary positions) and is why the network loses sacrifices it had found. Search (A3) does not
have this problem, because it evaluates the position after the sacrifice rather than relying on the
one-pass prior.

## Caveats

- **Attribution patching is first-order.** The ranking was checked with exact ablations on held-out data;
  only the verified numbers are claims.
- **Fragile decisions.** Even random perturbations fix 16–24% of these failures, so they are close calls.
  The last MLP's effect (39%) is well above that and specific to dropped moves (14% on never-top failures).
- **"Sacrifice-like" is a one-move static test**, not a full exchange evaluation; puzzle themes are
  crowd-sourced.
- **Ablation is not a fix.** Removing the last MLP costs 6 points of agreement overall. A targeted
  intervention (steering only the "safety" direction of its output) was not attempted here.
