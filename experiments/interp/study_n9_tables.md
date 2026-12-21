# Interpretability study: `weights/n9_full_ema`

Positions: 2000 for ablations, 1500 for probes (80/20 split), held-out 300 for the lens.

## 1. Ablations

Baseline: agreement with Stockfish's best move 57.6%, cross-entropy to Stockfish's moves 1.321.

**Biases removed from every layer**

| Removed | Agreement | Cross-entropy |
|---|---|---|
| no position table | 34.3% | 2.208 |
| no relation input | 17.2% | 2.932 |
| neither | 12.7% | 3.129 |

**Heads that matter most (mean-ablated one at a time)**

| Layer | Head | Cross-entropy change | Agreement change |
|---|---|---|---|
| 1 | 7 | +1.584 | -36.2 pts |
| 1 | 6 | +0.842 | -19.1 pts |
| 1 | 3 | +0.124 | -3.3 pts |
| 3 | 4 | +0.102 | -2.1 pts |
| 1 | 2 | +0.099 | -5.0 pts |
| 1 | 1 | +0.054 | -2.9 pts |
| 1 | 8 | +0.046 | -2.8 pts |
| 2 | 4 | +0.040 | -2.6 pts |
| 1 | 5 | +0.037 | -1.9 pts |
| 6 | 7 | +0.036 | -1.6 pts |
| 3 | 3 | +0.034 | -1.6 pts |
| 11 | 5 | +0.032 | -1.7 pts |

**Per layer: largest and median head effect (cross-entropy change)**

| Layer | Largest | Median | Heads with effect > 0.02 |
|---|---|---|---|
| 1 | +1.584 | +0.099 | 7 |
| 2 | +0.040 | +0.010 | 2 |
| 3 | +0.102 | +0.011 | 2 |
| 4 | +0.023 | +0.008 | 1 |
| 5 | +0.021 | +0.010 | 1 |
| 6 | +0.036 | +0.012 | 2 |
| 7 | +0.025 | +0.013 | 1 |
| 8 | +0.013 | +0.007 | 0 |
| 9 | +0.023 | +0.011 | 1 |
| 10 | +0.019 | +0.014 | 0 |
| 11 | +0.032 | +0.002 | 1 |
| 12 | +0.012 | +0.004 | 0 |
| 13 | +0.028 | +0.016 | 2 |

## 2. Linear probes (layer 0 = embeddings)

| Layer | piece on the square | attacked by the opponent | defended by own pieces | from-square of Stockfish's move | to-square of Stockfish's move | in check | material balance |
|---|---|---|---|---|---|---|---|
| 0 | 1.00 | 0.70 | 0.71 | 0.50 | 0.50 | 0.54 | 1.00 |
| 1 | 1.00 | 1.00 | 1.00 | 0.64 | 0.52 | 0.90 | 0.99 |
| 2 | 1.00 | 1.00 | 1.00 | 0.64 | 0.56 | 1.00 | 0.99 |
| 3 | 1.00 | 1.00 | 1.00 | 0.68 | 0.56 | 0.98 | 0.98 |
| 4 | 1.00 | 1.00 | 1.00 | 0.67 | 0.61 | 0.98 | 0.98 |
| 5 | 1.00 | 1.00 | 1.00 | 0.68 | 0.59 | 0.94 | 0.97 |
| 6 | 1.00 | 1.00 | 1.00 | 0.67 | 0.58 | 0.94 | 0.97 |
| 7 | 1.00 | 1.00 | 1.00 | 0.68 | 0.58 | 0.89 | 0.97 |
| 8 | 1.00 | 0.99 | 1.00 | 0.67 | 0.63 | 0.93 | 0.97 |
| 9 | 1.00 | 0.99 | 0.99 | 0.66 | 0.66 | 0.93 | 0.96 |
| 10 | 1.00 | 0.99 | 0.98 | 0.67 | 0.65 | 0.89 | 0.95 |
| 11 | 1.00 | 0.98 | 0.98 | 0.64 | 0.68 | 0.97 | 0.94 |
| 12 | 1.00 | 0.98 | 0.97 | 0.74 | 0.71 | 0.97 | 0.92 |
| 13 | 0.99 | 0.94 | 0.91 | 0.67 | 0.69 | 0.93 | 0.88 |

Metric: balanced accuracy (binary), accuracy (piece), R^2 (material). Base rates: attacked by the opponent 46.9%, defended by own pieces 46.7%, in check 8.0%.

## 3. Logit lens and tuned lens

Stockfish's best move is a capture in 25.7% of the held-out positions.

| Layer | Capture (logit) | Capture (tuned) | = Stockfish (logit) | = Stockfish (tuned) | = final (logit) | = final (tuned) |
|---|---|---|---|---|---|---|
| 1 | 64.0% | 45.7% | 25.0% | 33.0% | 27.3% | 32.7% |
| 2 | 58.7% | 34.7% | 26.3% | 37.3% | 30.7% | 42.3% |
| 3 | 61.3% | 36.7% | 32.0% | 40.0% | 36.7% | 48.0% |
| 4 | 48.7% | 32.7% | 36.3% | 44.3% | 37.7% | 50.7% |
| 5 | 41.0% | 29.7% | 34.3% | 44.0% | 40.0% | 53.0% |
| 6 | 40.0% | 30.3% | 38.0% | 46.0% | 41.7% | 54.7% |
| 7 | 31.7% | 28.7% | 36.7% | 46.3% | 43.0% | 59.7% |
| 8 | 39.0% | 27.0% | 41.3% | 49.0% | 48.0% | 61.0% |
| 9 | 33.3% | 27.3% | 50.0% | 53.7% | 62.3% | 67.3% |
| 10 | 28.0% | 26.0% | 51.3% | 56.3% | 65.7% | 73.3% |
| 11 | 25.7% | 25.7% | 56.0% | 58.0% | 73.3% | 77.3% |
| 12 | 24.0% | 26.0% | 57.3% | 59.0% | 79.3% | 80.7% |
| 13 | 25.3% | 25.3% | 61.0% | 61.0% | 100.0% | 100.0% |

## 4. Last-layer heads

**What each head attends to, by the piece on the key square (lift = attention share / share of squares)**

| Head | Top three by lift | Lift of each |
|---|---|---|
| 1 | own N, own B, own Q | 2.8x, 2.6x, 2.5x |
| 2 | own N, own Q, own B | 4.4x, 3.5x, 3.3x |
| 3 | own R, own B, own N | 5.4x, 4.0x, 3.4x |
| 4 | own N, own Q, own B | 3.2x, 2.7x, 2.4x |
| 5 | own Q, own B, own N | 9.7x, 6.9x, 6.7x |
| 6 | own B, own Q, own K | 3.1x, 2.6x, 2.6x |
| 7 | own P, own R, own N | 2.7x, 2.3x, 2.2x |
| 8 | own N, own R, own P | 3.3x, 2.9x, 2.5x |

**Queen test** (546 positions where the own queen is on the board and not on d1; attention from own pieces)

| Head | To the own queen's square | To d1 | Uniform |
|---|---|---|---|
| 1 | 2.8% | 2.6% | 1.6% |
| 2 | 5.8% | 2.2% | 1.6% |
| 3 | 2.7% | 2.9% | 1.6% |
| 4 | 3.9% | 2.9% | 1.6% |
| 5 | 17.5% | 2.0% | 1.6% |
| 6 | 3.2% | 2.8% | 1.6% |
| 7 | 1.2% | 1.6% | 1.6% |
| 8 | 2.5% | 2.2% | 1.6% |

**Reach test: attention to the squares the piece attacks or defends**

| Head | On its reach | Chance |
|---|---|---|
| 1 | 29.8% | 6.7% |
| 2 | 9.5% | 6.7% |
| 3 | 23.2% | 6.7% |
| 4 | 14.0% | 6.7% |
| 5 | 9.6% | 6.7% |
| 6 | 23.4% | 6.7% |
| 7 | 1.8% | 6.7% |
| 8 | 35.3% | 6.7% |

## Massive activations

| Layer | Max abs value | Dimensions over 100x the median dimension | Share of the squared norm in them |
|---|---|---|---|
| 0 | 16 | - | 0.0% |
| 1 | 83,636 | - | 0.0% |
| 2 | 159,308 | - | 0.0% |
| 3 | 196,425 | - | 0.0% |
| 4 | 230,696 | - | 0.0% |
| 5 | 251,367 | - | 0.0% |
| 6 | 285,897 | - | 0.0% |
| 7 | 315,915 | - | 0.0% |
| 8 | 356,768 | - | 0.0% |
| 9 | 383,590 | - | 0.0% |
| 10 | 438,137 | - | 0.0% |
| 11 | 476,038 | - | 0.0% |
| 12 | 648,702 | - | 0.0% |
| 13 | 8,404,216 | - | 0.0% |
