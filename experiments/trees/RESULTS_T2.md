# T2 results: a tree and a targeted edit for every layer-8 feature (2026-12-27)

Design, fixed before the run: [DESIGN_T2.md](DESIGN_T2.md). First study: [RESULTS.md](RESULTS.md). The list: [CATALOGUE.md](CATALOGUE.md) (118 features), all details in `catalogue.json`.

**In short**
- **All three rules are confirmed on features T1 had not looked at.** T1's exploratory reading stands.
- **Trust a tree's first condition, not its details.** 78% of first conditions really drive the feature; of the later ones that the tree says matter, 36%.
- **118 of 2,048 features (6%) end up with an explanation that survived every edit we could make,** 63 of them about how pieces relate.
- **A good fit is no guide to which trees are right.** Median R² is 0.61 where the first condition drives the feature and 0.63 where it does not.

| Rule, on the fresh features | Result | |
|---|---|---|
| C1 17-27% of features described by 8 leaves | 20.9% (343 of 1,645); one split: 2.6% | confirmed |
| C2 ≥ 70% of testable root conditions drive their feature | 78% (95% interval 68 to 87%), 82 trees | confirmed on the estimate; the interval reaches below 70% |
| C3 need relational facts: trained ≥ 3%, random network ≤ 1% | 5.4% (89 of 1,645) against 0.2% (3 of 1,648) | confirmed |

Controls here were matched on piece value (median gap 0.1 pawns), which T1's were not. Median activation left: 8% after breaking the root condition, 98% after the control.

## Which conditions can be believed

Share that drive the feature, fresh features (number tested):

| Kind of condition | First in the tree | Later in the tree |
|---|---|---|
| a certain piece can move or capture here | 84% (37) | 52% (21) |
| a certain kind of piece attacks or defends it | 84% (19) | 62% (39) |
| a capture here wins material | 92% (12) | 0% (1) |
| counts or comparisons of attackers | 20% (10) | 52% (48) |
| material, piece count, castling, check | 100% (2) | **9%** (88) |
| other | 100% (2) | 50% (20) |

- **Whole-board facts deep in a tree are the usual false detail.** They probably stand in for the kind of position (opening or endgame), and taking one piece off does not change that.
- **Trees on features that need relational facts are the reliable ones:** 94% of their first conditions hold (67 tested; exploratory).

## All 433 described features

| Verdict | Features |
|---|---|
| **Checked:** every condition we could test, and that the tree says matters, drives it | 118 |
| **Refuted:** at least one does not (often a later detail while the first holds) | 151 |
| **Not testable:** mostly "which piece stands here", place on the board, or too few boards | 164 |

- The other 1,615 features have no 8-leaf tree with R² ≥ 0.5 on these 70 facts.
- For 107 of the 118 checked features, only one condition could be tested. "Checked" means nothing contradicted it, not that the whole tree is proven.

## What the checked features are about

Extending the pilot's finding that layer 8 maps candidate moves, there are features for: material that can be won on a square, by us or by them, some only above a certain size (1438, 1484, 291);
bishops and rooks with no moves (725, 695, 334); the king when attacked (209, 488); and squares a particular piece can reach (310, 1646).

## Advice for using trees here

1. Read the first condition, then test it by editing boards. Treat the rest of the tree as a guess.
2. Leave material, piece count and castling out of the fact list, or test them against whole different positions instead of single edits.
3. The largest gap is still the 79% of features no small tree describes. That needs new facts, or the LLM.

## Limits

- "Drives" is about the feature's activation, not the network's move.
- Removing a piece is one kind of edit. A condition about the whole position may be real and still not respond to it.
- One layer and one dictionary. The random network's dictionary was trained on 4,000 boards, the trained one's on 10,000.

Code: `tools/tree_catalogue.py`, `tools/tree_catalogue_report.py`, with T1's tools.
