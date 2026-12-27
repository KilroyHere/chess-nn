# T1. Do distilled trees tell us something true about this network? Design

Written 2026-12-27, before any measurement. Subject `weights/n9_full_ema` (9M); comparison `weights/l1long_d14_ema` (1M) and Stockfish 16.

**Terms.** *Pedagogical* rule extraction treats the network as an oracle: only inputs and outputs. *Decompositional* opens it up; *eclectic* mixes the two.
Question A below takes its target from inside the network, so it is eclectic. Question B is strictly pedagogical.

**Readable** means at most 8 leaves for A and 16 for B. Larger trees are reported only to show what the size limit costs.

**Splits** (`tools/hooked.py`): fit on `dev`, report on `test`. `reserve` is not touched. Leaf counts are fixed here, not tuned.

## A. When does a layer-8 sparse feature fire?

Why: there is an answer key (the LLM pilot's 80 held-out cases for each of U1-U5), and trees are free, so they can be run on hundreds of features where the LLM cost about $1 each.

- **Input:** about 90 chess facts per square (which kinds of piece attack it or can move there, for both sides; exchange result; pins; king distance; checks; material...).
- **Target:** the feature's activation on that square. **Metric:** held-out R² (and Spearman on the pilot items).
- **Census:** 400 random features of the 2,048, plus U1-U5. For each: trees of 2, 4, 8, 16 and 32 leaves, ridge regression, boosted trees.
- **Controls:** the same for 400 features of a dictionary trained on a randomly initialised network; activations shuffled between boards with the square kept fixed.
- **Edits:** take one random non-king piece off a test board. Compare the change the tree predicts with the change in the feature, on all squares except the edited one. *Edit R²* is the share of that change explained (it can be negative).
- **More queries (TREPAN's idea):** same number of training boards, all real or half of them edited. Does edit R² rise?
- **Stability:** 10 refits on resampled boards: same root split? overlap of the split facts? agreement of the predictions?

| Rule | Passes if |
|---|---|
| A1 as good as the LLM | mean Spearman of the 8-leaf tree on U1-U5 is no more than 0.05 below the LLM's (0.75) |
| A2 trees beat single labels | share of features with 8-leaf R² ≥ 0.5 is ≥ 10%, and at least twice the share for one split |
| A3 about the trained network | on the features passing A2, the trained network needs more than piece identity: median R² lost when the 'which piece stands here' facts are the only input is ≥ 0.2, while for the random network it is not |
| A4 holds under edits | median edit R² of the features passing A2 is ≥ 0.5 |
| A5 stable | the root split's fact comes back in ≥ 80% of refits (median feature) |

Verdict for A: *trees help* if A2, A4 and A5 pass. A1 and A3 say how much is new.

## B. Which moves does the network prefer?

Why: it is the plain version of the user's question, and it tests the main risk head on: a tree that only says "the network plays sensible chess".

- **Input:** about 45 facts per legal move (piece, capture, exchange result, check, what it attacks, whether the piece was in danger...).
- **Target:** the rank of the move among the legal moves, as 1/log2(1 + rank), the same function for the 9M, the 1M and Stockfish (depth 8, all moves). Trees for each, same size.
- **Fidelity:** top-1 agreement with the oracle and share of move pairs ordered as the oracle does (pairs with at least one of its top three). Accuracy: the same against Stockfish.
- **Specificity (the key test):** move pairs that the 9M and the 1M order oppositely, both by ≥ 0.7 in log-probability, one of the two moves having p ≥ 0.05 in either. Does the 9M's tree side with the 9M? Chance is 50%.
  Same against Stockfish (it separates the two by ≥ 0.05 win probability).
- **Contrast trees:** fitted directly to (9M − 1M) and (9M − Stockfish). If trees can show what is peculiar to this network, it is here. Metric: held-out R².
- **Edits:** as in A; change in the gap between the network's top move and its other top-five moves, tree against network.
- **Stability:** 10 refits.

| Rule | Passes if |
|---|---|
| B1 faithful at readable size | the 16-leaf tree's pair ordering is within 5 points of boosted trees' |
| B2 specific | the 9M tree sides with the 9M in ≥ 55% of 9M-vs-1M conflicts, 95% interval above 50% |
| B3 contrast | a 16-leaf contrast tree reaches held-out R² ≥ 0.05 for either contrast |
| B4 holds under edits | correlation of predicted and actual change ≥ 0.3 |

Verdict for B: *trees tell us about this network* only if B2 or B3 passes. My expectation: B1 may pass, B2 and B3 will probably fail.

Anything looked at after these results is marked as exploratory.

## Amendment, before any measurement: TREPAN against an ordinary tree

The user suggested TREPAN (Craven and Shavlik 1995). It joins as a second method in A and B (`tools/trepan.py`). It keeps what defines the original: best-first growth, *m-of-n* splits
("at least 2 of these 3 facts") and asking the network about more cases where a branch has little data. Changes for this problem: numeric targets, so splits are chosen by variance
instead of information gain; queries are real boards with one piece removed, since a random list of facts is not a chess position.

- An m-of-n split packs several conditions into one, so it is compared at equal leaves (8 for A, 16 for B) **and** with an ordinary tree of about as many conditions in total.
- **TREPAN becomes the method to use** if it beats the ordinary tree of equal conditions by ≥ 0.02 (median over features) in held-out R² or edit R² without losing ≥ 0.02 in the other.
- To see which part helps, it runs with and without queries. In A this uses U1-U5 and the first 100 census features.

Clarifications. A3 compares 8-leaf trees on all facts with 8-leaf trees on the 15 'what stands here' facts only. A uses 70 square facts and B 47 move facts, checked against python-chess.
A fits on 6,000 `dev` boards that the sparse dictionary was not trained on and reports on 1,500 `test` boards. Rows are all active squares (at most 15,000 per feature) plus 30,000 silent ones, weighted back to their true share.

## Added after seeing the first edit numbers (exploratory): targeted edits

Seen so far: U1-U5 and the TREPAN comparison, where random one-piece edits gave an edit R² near 0 for the median feature. Random edits mostly miss the concept, so this test aims at it.

For each feature whose 8-leaf tree passes R² ≥ 0.5 (and U1-U5): take `test` squares where the feature is strongly active (top quarter) and the tree's root condition holds in its 'high' direction.
Remove one piece, not on that square, so that the **root condition flips**; and on the same board remove another piece of the same side so that it **does not**. Up to 40 boards per feature.
Report how much of the activation survives each edit. *The network uses the concept* if the flip removes at least 50 points more of the activation than the control does. A concept that is a fact about which piece
stands on the square cannot be tested this way and is counted apart.
