# T1 results: do distilled trees tell us something true about this network? (2026-12-27)

*Followed up the same day on all 2,048 features: [RESULTS_T2.md](RESULTS_T2.md). It confirms the targeted-edit result, and finds that the later conditions of a tree are mostly wrong about the cause.*

Design and rules, written before measuring: [DESIGN.md](DESIGN.md). Everything ran free on 4 CPU cores.

**Verdict.**
- **A tree for the whole move choice does not help.** It describes sensible chess, not this network. It fails all four rules, and more leaves or boosted trees do not rescue it.
- **Trees on single internal features do help, as a cheap way to propose explanations.** An 8-leaf tree describes 22% of layer-8 features (R² ≥ 0.5). A single condition describes 5.5%.
- **They are proposals, not findings.** A fixed rule (edits) failed, and in the follow-up test 6 of 27 readable trees named a condition that does not drive the feature. Each tree needs a targeted edit before it is believed.
- **TREPAN is slightly better on features, not on moves,** and its rules are harder to read.

## A. When does a layer-8 feature fire?

| Rule, fixed beforehand | Result | |
|---|---|---|
| A1 within 0.05 of the LLM on U1-U5 (Spearman) | 0.700 against 0.752, 0.052 below | **fails, narrowly** |
| A2 ≥ 10% of features at R² ≥ 0.5, twice the one-split share | 22.2% against 5.5% (400 random features) | passes |
| A3 needs more than piece identity; random network does not | 0.53 of R² lost; random network 0.85 | **fails: the rule was badly chosen**, see below |
| A4 median edit R² ≥ 0.5 | 0.04 (boosted trees 0.11) | **fails** |
| A5 same root split in ≥ 80% of refits | 100% for the median feature; 87% of features reach 80% | passes |

By the pre-set verdict (A2, A4 and A5 must all pass), trees do **not** pass for A. What follows explains why we still think they are useful.

**What the size limit and the facts cost.** Median held-out R² on the same 100 features: linear 0.08, tree with 8 leaves 0.28, 32 leaves 0.35, boosted trees 0.43. So more than half of the variation in a typical feature is not in our 70 facts at any size.

**Against the LLM pilot, same 80 held-out cases per feature (Spearman):**

| | No explanation | LLM | One split | Tree, 8 leaves | TREPAN, 8 leaves | Boosted |
|---|---|---|---|---|---|---|
| U1 | 0.31 | 0.82 | 0.81 | 0.84 | 0.85 | 0.88 |
| U2 | 0.52 | 0.69 | 0.74 | 0.75 | 0.73 | 0.82 |
| U3 | 0.34 | 0.79 | 0.74 | 0.77 | 0.75 | 0.81 |
| U4 | 0.39 | 0.78 | 0.75 | 0.76 | 0.76 | 0.82 |
| U5 | 0.59 | 0.68 | 0.35 | 0.39 | 0.52 | 0.79 |
| mean | 0.43 | **0.75** | 0.68 | **0.70** | **0.72** | 0.82 |

- The trees found the pilot's claims for U1-U4 from the raw numbers, and a sharper one for U5: *they win material by capturing here*.
- **Not a fair race in either direction.** The trees used 6,000 boards, the LLM 20 cases; from the same 20 cases a tree gets only 0.54. And the fact list was written after reading the pilot, so the right facts were on offer.

**Targeted edits (exploratory, designed after the random edits came out near zero).** Random edits rarely touch the concept. So we removed the one piece that makes the tree's root condition true, and on the same board another piece of the same side that leaves it true.

| | Activation left after flipping the condition | After the control |
|---|---|---|
| median of 31 features | **3%** | 96% |
| U1 / U2 / U3 / U4 / U5 | 0 / 10 / 2 / 0 / 2% | 100 / 101 / 94 / 104 / 95% |

- **21 of the 27 census features tested use their root condition** (at least 50 points more lost than in the control), and so do the other four pilot features.
- **The six that do not** include features 899 and 965, whose trees have R² of 0.70 and 0.68: accurate, readable and wrong about the cause.
- Not testable this way: 39 passing features whose root is just "which piece stands here", and 23 with too few suitable boards. Only the root condition was tested, not the rest of the tree.

**The random network again (A8's warning).** More of its features pass: 64% of the 256 that could be scored. So a tree that fits is not evidence of learning. But they split on file, rank and castling rights.
A better question, asked afterwards: how many features need *relational* facts (attacks, reach, exchanges, king distance), losing ≥ 0.2 R² without them? **Trained 6.0% of all features (24 of 400), random 0.4% (1 of 256).**
That is the number to use. Most of the trained network's 22% are also mostly about what stands where.

## B. Which moves does the network prefer?

| Rule, fixed beforehand | Result | |
|---|---|---|
| B1 16 leaves within 5 points of boosted trees (move pairs in the network's order) | 78.3% against 87.7% | **fails** |
| B2 sides with the 9M in ≥ 55% of 9M-vs-1M conflicts | 33% (22 to 46%), 145 pairs from 81 positions | **fails** |
| B3 contrast tree R² ≥ 0.05 | 9M minus 1M: 0.00; 9M minus Stockfish: 0.02 | **fails** |
| B4 predicted against actual change under edits ≥ 0.3 | 0.20 | **fails** |

- **It picks the network's move 26% of the time** (random 8%, boosted trees 41%, the 1M model 85%). Accuracy against Stockfish: 23%.
- **It is not about this network.** The tree fitted to the 1M predicts the 9M equally well (78.2%), and the one fitted to Stockfish nearly so (75.9%). Where the 9M and the 1M disagree, the 9M's own tree tends to side with the 1M: it knows the obvious move, and the 9M saw more.
- **What is peculiar to the 9M is not in these facts.** Even boosted trees explain none of the 9M-1M difference, and 4% of the 9M-Stockfish difference.
- **A flaw we corrected.** The target's average depends on the number of legal moves, so the root split was wasted on that. With the target centred per position (exploratory): order 79.4% against 87.8%, conflicts 36%, contrasts 0.00 and 0.02, edits 0.24. Still fails all four.
- One dev position was left out: a board with 48 pawns that crashes Stockfish 16.

## TREPAN or an ordinary tree?

| | Ordinary, 8 leaves | TREPAN, 8 leaves | Ordinary, as many conditions as TREPAN |
|---|---|---|---|
| Conditions to read (median) | 7 | 26 | 26 |
| Features: median R² | 0.28 | 0.32 | 0.35 |
| Features: median edit R² | 0.00 | 0.01 | −0.01 |

- On features it just meets the pre-set rule: paired gain in edit R² of +0.020 (0.006 to 0.035), R² unchanged (−0.002). The gain comes with the extra queries: without them it is −0.006.
- On moves it does not: R² 0.33 against 0.35 for an ordinary tree with as many conditions (57).
- The absolute gain is small and its "at least 2 of these 4" rules are harder to read. **Use the ordinary tree to read, and spend the queries on targeted edits.**

## What to do next

1. **Use trees as a free first pass on features:** tree, then targeted edit, then keep only what survives. The LLM is worth paying for where the tree fails, since it can name facts we did not list. Running all 2,048 features at one layer takes about 20 minutes here.
2. **Grow the fact list where boosted trees also fail.** That gap (0.43 of 1) is the largest, and is where the unexplained part of the network is.
3. **Do not distil the policy or the mistakes into a tree** with facts like these. The 9M-1M and 9M-Stockfish contrasts say there is nothing readable to find.

## Limits

- One layer, one dictionary, 400 features; "describes" means R² ≥ 0.5, a chosen line. A sparse feature is itself an approximation of the network.
- The targeted edits remove pieces, so material changes too; the control removes a same-side piece but not one of equal value. They show the feature follows the condition, not that the network's move depends on it.
- The random network's dictionary was trained on 4,000 boards, A8's on 10,000.
- Stockfish at depth 8 is a weak judge of close moves; the 9M-1M comparison does not depend on it.
- The 9M-1M conflicts are few, so that interval is wide.

Code: `tools/tree_feats.py` (facts), `tools/trepan.py`, `tools/tree_data.py`, `tools/tree_features.py`, `tools/tree_targeted.py`, `tools/tree_relational.py`, `tools/tree_summary.py` (A); `tools/tree_moves.py` (B). Results: `a_*.json`, `b_*.json`, trees included.
