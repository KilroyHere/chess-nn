# Results of the LLM pilot (2026-12-27)

Plan and rules, fixed before the run: [PILOT_PLAN.md](PILOT_PLAN.md). Opus 5.6 explained and predicted, through isolated headless Claude Code. 488 calls, none failed, $11.11 at list price (cap $20).

**1. Against our own explanations: inconclusive by our own rule.** Only 2 of 5 known targets left at least 0.15 between "no explanation" and ours (three were needed). With no explanation
at all, the reader already ordered cases well, because how we chose the highlighted squares gives much of the answer away.

**2. On features nobody could explain: a useful result.** Explanations beat no explanation by 0.32 on average (0.24–0.41), and beat shuffled ones for all five. We then tested the claims on new boards, and four of five held up.

## Scores

Spearman correlation between predicted and measured numbers on 80 new cases per target (95% bootstrap interval for the gain).

| Target | No explanation | From shuffled numbers | **LLM's** | Ours | LLM's − none |
|---|---|---|---|---|---|
| K1 queen in danger | 0.87 | 0.60 | **0.90** | 0.89 | +0.03 (−0.04 to 0.10) |
| K2 opponent's queen | 0.46 | 0.15 | **0.80** | 0.76 | +0.34 (0.18 to 0.50) |
| K3 last MLP, sacrifices | 0.31 | −0.05 | **0.68** | 0.64 | +0.37 (0.17 to 0.57) |
| K4 reply square | 0.24 | −0.10 | **0.28** | 0.34 | +0.04 (−0.12 to 0.19) |
| K6 follow-up square | 0.65 | 0.53 | **0.65** | 0.60 | 0.00 (−0.07 to 0.08) |
| U1 | 0.31 | 0.19 | **0.82** | | +0.51 (0.31 to 0.71) |
| U2 | 0.52 | −0.02 | **0.69** | | +0.17 (−0.04 to 0.39) |
| U3 | 0.34 | 0.31 | **0.79** | | +0.45 (0.25 to 0.65) |
| U4 | 0.39 | 0.37 | **0.78** | | +0.39 (0.21 to 0.59) |
| U5 | 0.59 | 0.42 | **0.68** | | +0.09 (−0.06 to 0.25) |

- On the two targets that qualify (K2, K3) the LLM's explanations are at least as good as ours (recovery 114%, 99–145%). Two targets are too few for a conclusion.
- **Real beats shuffled on all ten** (known +0.44, unknown +0.50), but that overstates the gain: a story from shuffled numbers *misleads* the reader and scores below no explanation at all on every target.
- **It does make up stories.** On shuffled numbers it wrote specific, plausible explanations with an average confidence of 50 of 100, once 93, against 82 on real ones. Confidence helps but is not a safe filter.
- **Where it failed: K4,** the noisiest known target. One explanation built a "back-rank mate" story on a single high case; the other named the right square, but weakly.

## Testing its claims on new boards (`tools/move_features.py`)

The two explanations of each unknown feature mostly agreed: the feature marks squares *a certain piece can move to*. Tested on 1,000 test positions the pilot did not use, all 64 squares.

| Feature | Claim | True when strongly active* | True anywhere | Effect of removing the feature |
|---|---|---|---|---|
| U1 | our bishop can move here | **93%** | 8% | those bishop moves −0.19, other bishop moves +0.26 |
| U2 | our knight can move here | **86%** | 7% | those knight moves −0.25, other knight moves +0.28 |
| U3 | their knight can jump here | **94%** | 7% | our moves to those squares +0.21: it warns us off them |
| U4 | our pawn can push here | **97%** | 10% | not specific: those pushes −0.04, other pieces' moves there −0.12 |
| U5 | a strong move of theirs lands here | 99.7% *some* piece can move there | 34% | our moves *from* those squares −0.46: it says "move the threatened piece" |

*Top quarter of active squares. Over all active squares: 65%, 52%, 65%, 84%, 95%. Effects are logits relative to the other legal moves.

- The features are graded: the LLM also said the number rises with how sensible the move is. That part, and U5's word "strong", is supported by the held-out predictions but was not tested separately.
- So at layer 8, the features with the most effect on the policy form **maps of candidate moves by piece kind, for both sides**.
- **Correction to A8.** A8 tried 21 labels, none of the form "this piece can move here", and called these features unexplained. The labels were too narrow for these five. It does not change the
  overall picture: only 2% of layer-8 features have a single piece kind able to move there on ≥ 80% of their active squares.

## Reading and limits

- An LLM can turn good measurements into short, correct, testable explanations of single features. It cannot be trusted alone: checks on new data are what separate its real findings from its stories.
- For heads and causal effects our item design was the weak point. A better test shows neutral, randomly chosen squares, as for the unknown features.
- Five features, picked for large causal effect and for being active on 0.5–20% of squares; they are not typical of the 2,048. Explainer, reader and the author of the prompts are the same kind of model.
- By the fixed rules this is neither "go on" nor "stop" for the known targets. The unknown-feature criterion (at least 3 of 5) is met with 5 of 5.
