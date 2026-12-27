# T2. Tree, then targeted edit, on all 2,048 layer-8 features. Design

Written 2026-12-27 after T1 ([RESULTS.md](RESULTS.md)) and before this run. T1's targeted edits were exploratory; the 1,648 features T1 did not sample are the confirmation set, and the rules apply to them alone.

- **Trees:** as in T1 (8 leaves, 6,000 dev boards, R² on 1,500 test boards). *Described* = held-out R² ≥ 0.5.
- **Edits:** on 4,000 further `test` boards that nothing has been scored on. Up to 40 boards per condition, at least 10 or it is *not testable*.
- **Which conditions:** T1 tested only the root. Now every condition on the path to the tree's highest leaf, except which piece stands on the square. The square must be strongly active (top quarter) and meet the whole path.
- **Control:** a removal on the same board, same side, that leaves every condition on the path true, chosen closest in piece value to the flipping removal (T1 did not match value).
- **Drives the feature:** the flip removes at least 50 points more of the activation than the control does (T1's rule).
- **Checked explanation:** a described feature with at least one testable condition, all of whose testable conditions on the path that the tree itself says matter (predicted loss ≥ 50 points) drive it. *Refuted*: at least one of those does not.

| Rule (fresh features only) | Confirmed if |
|---|---|
| C1 trees describe about a fifth of features | share described between 17% and 27% |
| C2 root conditions are mostly real | ≥ 70% of testable root conditions drive their feature |
| C3 relational facts are learned | share of features losing ≥ 0.2 R² without relational facts: trained ≥ 3%, random network ≤ 1% |

Output: `catalogue.json`, one entry per described feature with its tree, the tested conditions and the verdict.

**Amendment, before any result:** an edit that flips a later condition must leave the earlier conditions on the path true (other facts), so that a later condition gets no credit for the root's effect.
