# A8. Sparse features (CPU run)

*Corrected 2026-12-27 by [PILOT_RESULTS](PILOT_RESULTS.md): the 21 labels below had none of the form "this piece can move here". The most influential layer-8 features turn out to be exactly that.*

**What was done.** We trained TopK sparse autoencoders (2,048 features, k = 32 active per square) on the
residual stream of the 9M model after layers 4, 8 and 12. Inputs were standardised per dimension (the raw
stream reaches ~1e6). Training data: 10,000 `dev` positions × 64 squares = 640K vectors per layer, 2,500
steps of 4,096 vectors. Scoring: 1,000 `test` positions. Control: the same recipe on a **randomly
initialised** network of the same architecture (layer 8). This was a CPU-sized run; no GPU was used.

Code: `tools/sae.py`. Results: `sae/summary.json`. Dictionaries: `sae/L4.pt`, `sae/L8.pt`, `sae/L12.pt`
(fp16 weights plus the standardisation). Top-activating examples per feature, as (validation row, square,
activation), with the best-matching label: `sae/L*_top.json`, ready for labelling in Phase B.

## Results

| Layer | Variance unexplained | Splice: agreement (intact 56.5%) | Splice: KL | 32-component PCA splice: agreement / KL | Mean of dev splice: agreement / KL |
|---|---|---|---|---|---|
| 4 | 7.0% | 55.2% | **0.021** | 45.9% / 0.313 | 9.8% / 1.77 |
| 8 | 10.3% | 54.7% | **0.034** | 43.5% / 0.377 | 8.4% / 1.77 |
| 12 | 11.6% | 55.0% | **0.030** | 49.8% / 0.167 | 8.3% / 1.77 |

"Splice" replaces the residual stream at that layer, on every square, with the reconstruction and runs the
rest of the network.

**The dictionaries are faithful to the network.** Splicing any of them in costs 1.3–1.8 points of
agreement and KL ≤ 0.034. That is 5–15× closer than a PCA with the same number of active dimensions. All
2,048 features are alive in every layer.

**Matching features to known concepts.** For each of 21 square labels, we take the single feature whose
activation best separates the label (AUC):

| Label | L4 | L8 | L12 | Random-init network (L8) |
|---|---|---|---|---|
| each of the 12 piece kinds | 0.98–1.00 | 0.99–1.00 | 0.88–1.00 | 1.00 |
| empty square | 0.57 | 0.57 | 0.57 | 0.86 |
| attacked by the opponent | 0.63 | 0.61 | 0.61 | 0.56 |
| defended by own pieces | 0.61 | 0.59 | 0.59 | 0.57 |
| own piece hanging (attacked, undefended) | **0.98** | 0.86 | 0.80 | 0.84 |
| opponent piece hanging | **0.94** | 0.91 | 0.93 | 0.86 |
| own piece pinned to its king | 0.82 | 0.88 | **0.90** | 0.82 |
| own king in check | 1.00 | 1.00 | 1.00 | 0.99 |
| from-square of Stockfish's move | 0.70 | 0.64 | 0.75 | 0.80 |
| to-square of Stockfish's move | 0.62 | 0.61 | **0.72** | 0.54 |

Share of features whose best label reaches AUC 0.9: 2.7% (L4), 1.9% (L8), 1.9% (L12); random network 7.4%.

## Reading

1. **Matching single features to simple labels says little on its own.** A dictionary trained on the
   *random* network matches piece identity and check as well as the trained one, and has more
   label-matching features (7.4% vs ~2%). Its residual is essentially a function of the input (variance
   unexplained 0.004%), so its features are piece-on-square detectors. This repeats the leela-sae caveat:
   board facts are input, and finding them in a dictionary is not evidence of learned computation.
2. **Where the trained network differs from the control, it is in tactical facts.** Hanging pieces (own
   0.98 at L4 vs 0.84; opponent 0.94 vs 0.86), pins (0.90 at L12 vs 0.82) and the square Stockfish moves
   to (0.72 at L12 vs 0.54) have better single features in the trained network. These are the features to
   look at first.
3. **Dense facts are not sparse features.** "Attacked" and "defended" are linearly readable at AUC ~1.00
   from layer 1 (REPORT, A6), yet no single feature exceeds 0.63: they cover about half of all squares and
   live in dense directions that a k = 32 dictionary spreads over many features. Phase B should give the
   predictor both the dictionary features and these dense probe readouts.
4. **About 98% of features have no simple label.** Whether they mean anything chess-specific, as opposed to
   mixtures of piece, square and context, is exactly the question for LLM labelling scored on held-out
   activations against random features (Phase B).

## Caveats

- **CPU-sized run.** 3 layers, 640K training vectors, 2,500 steps. A GPU run (all 13 layers, more data,
  MLP transcoders) would give better dictionaries; it was not done (it needs approval for GPU spend).
- **AUC with many exact zeros.** Zeros share an averaged rank, so a feature that fires rarely but
  perfectly gets AUC well below 1 if its label is common. Best-feature AUCs are a lower bound on what a
  small set of features could read out.
- **Small labels.** Pinned pieces (56 squares in the test set) and check (82) are small labels; their AUCs
  are noisy.
- **Random-init control at layer 8 only.**
