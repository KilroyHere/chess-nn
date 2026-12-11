# Pawn: improvement backlog

Everything we could try to make the model stronger, beyond the plan already agreed. The state as of
11 December 2026:

- **Best model, keys180:** 981K parameters, 77.9% on DeepMind's 10K puzzles, about 2211 Elo against
  Stockfish 19 (p4_full replayed on the same harness: 2118).
- **Phase 4 model (p4_full):** 973K parameters, 76.4% puzzles, about 2132 Elo. DAgger round 2 on top of
  it: 76.2% puzzles, about 2159 Elo.

Gains below are educated guesses unless a source is given. "Elo" means against Elo-limited
Stockfish 19 on our match setup (600 games, ±15–20).

## Current method (keys180)

The recipe that produced the best model, so each new idea is tested against it:

- **Model:** 8 layers × 96 wide, 8 heads, GAB (board-shaped attention bias, 16 templates), MLP ×2,
  policy over legal moves only (`--legal-mask`), value head. One forward pass, no search.
- **Board relations:** `--rel-graph keys`. 10 exact relations computed from the board (visible
  rank/file and diagonal lines, x-rays split by own or opponent blocker and direction, knight, king,
  attacks, attacked-by) enter attention as learned keys, gated by the query. Flags:
  `--heads 8 --rel-bias --legal-mask --pad-heads --rel-graph keys`.
- **Data:** Lichess cloud evaluations, shards `train_000–089` (about 182M positions), 180M samples
  seen, batch 1024.
- **Training:** Muon (lr 0.02) plus AdamW (lr 0.003), 500 warmup steps, last 25% decayed, value
  weight 0.5, EMA 0.998. 2.0 h on one L40S.
- **Weights for play:** raw or EMA, whichever scores higher on the puzzles.
- **Measured by:** the 10K-puzzle DeepMind protocol and 600 games against Stockfish 19 at
  1600/1900/2200 (50 ms per move, repetition avoidance on).

## Done: best-line test (2026-12-09, card: experiments/cards/lines.md)

2M positions, 2 seeds per arm, against a baseline on the same data:

| Arm | Puzzles gain | Train speed | Verdict |
|---|---|---|---|
| Extra heads for moves 2–3 of the top line (`heads2`) | **+3.4 pts** (+3.7, +3.0) | −5% | **Adopt** |
| Autoregressive lines, 2 move tokens (`ar2`) | +2.7 pts | −42% | Drop: too slow, not better than heads |
| Autoregressive lines, 3 move tokens (`ar3`) | +2.1 pts | −46% | Drop |

The play-time model is unchanged. In games (600 per model vs Stockfish 19, card `lines_games.md`):
base 1584, `heads2` 1667 (**+83 Elo**), `ar2` 1664 (+80), so the puzzle gain holds in play and `ar2`'s
better reply prediction doesn't help. At 20M positions the gain did not hold (+0.3, recur20 below).

## Done: recur20 + ray20 at 20M positions (2026-12-10, cards: experiments/cards/recur20.md, ray20.md)

20M positions, 2 seeds per arm, control base20 (70.7% puzzles, 2003 Elo). Elo from 600 games per model
vs Stockfish 19 at 1600/1900/2200:

| Arm | Puzzles gain | 2000+ bands | Train speed | Elo (vs base20) | Verdict |
|---|---|---|---|---|---|
| Ray relations as gated keys (`ray_keys`) | **+2.8** | +2.8 | −24% | 2045 (**+42**) | Adopt (or ray_nogab) |
| Ray relations replacing GAB (`ray_nogab`, 4% fewer params) | **+2.4** | +1.5 | −13% | 2046 (**+43**) | **Adopt: best trade-off** |
| Ray relations as a bias (`ray_bias`) | +1.7 | +1.8 | −20% | 2022 (+20) | Not confirmed in play |
| Hard ray masks (`ray_mask_vis`, `ray_mask_xray`) | +0.8, +0.5 | +1.3, +1.4 | ~0% | — | Drop |
| Line refinement (`refine`, 3 repeats) | +1.5 | +1.5 | −77% | 2060 (**+57**) | Works, too costly to scale now |
| Top-line heads (`heads2`) | +0.3 | −0.5 | −4% | — | Drop: the 2M gain doesn't hold |
| Shared core run twice (`rec2`) | +0.3 (seeds disagree) | 0.0 | −31% | — | Drop |
| Shared core, 1-4 repeats (`recvar`) | −2.3 | −1.4 | about −37% | — | Drop: doesn't use extra repeats |

Exact board relations are the clear win: they help most on hard tactics and hold up in games.
Recurrent depth gives a 1M model nothing; refining lines helps but costs 4.3× training time.

## Done: ray stack at 20M and ray_keys at 180M (2026-12-10, cards: raystack20.md, ray180.md)

- **ray180 (180M positions, one seed): new best model.** Gated ray relations (`--rel-graph keys`) on
  Phase 4's exact recipe: **77.9% puzzles** (p4_full 76.4) and **2211 Elo** against p4_full's 2118
  on the same harness, **+93 Elo**. Ahead at every checkpoint of training.
- **raystack20** (gated relations with GAB removed, 2 seeds at 20M): ties ray_keys on puzzles (73.4%)
  with fewer parameters, +30 Elo over base20 (bar 35). It doesn't beat ray_nogab or ray_keys in games.

## Next

- Browser export of keys180 (the engine needs the relation computation), then DAgger on top of it.
- A 180M ray_nogab run: it matched ray_keys in games at 20M with fewer parameters and 13% less cost.
- Later: refine stacked on the chosen ray arm, made cheaper (fewer line tokens, 2 repeats).

## Priority shortlist

| # | Idea | Cost | Expected gain | Why first |
|---|---|---|---|---|
| 1 | ray_nogab at 180M, then train longer: 500M–1B positions | $3, then $5–12 | Same Elo at lower cost; then +30–60 Elo | Puzzles still rising at 180M; lowest risk |
| 2 | Distil from a 10–20M teacher | $30–50 | +50–150 Elo | How Leela gained 100+ Elo with Chessformer |
| 3 | Extra training targets: win/draw/loss, moves left | $1 to test | +0.5–1 pt | KataGo/Lc0 evidence; free at play time |
| 4 | Pin and check input features | $1 to test | 0 to +1 pt | Attacks are already in the ray relations; pins and checks are not |
| 5 | Deeper DAgger labels (≥1M nodes), bigger rounds | $13 per 2M positions | Unclear | Round 2 showed +27 Elo on shallow labels |

## A. Scale and training

| Idea | What | Why / evidence | Cost | Expected gain |
|---|---|---|---|---|
| Train longer | Same model, 500M–1B fresh Lichess positions | Puzzles: 71.1% (51M) → 73.7% (102M) → 76.4% (180M), still rising | $5–12 | +30–60 Elo |
| Bigger model | 4M or 10M parameters (drops the under-1M claim) | Chessformer: 2.5M → 4M = +87 Elo. DeepMind's 9M model plays about 2000 Elo vs humans | 3–10× compute per position | +150–250 Elo at 4M |
| Distillation | Train a 10–20M teacher on Stockfish data, then train the 1M student on its full move distributions over about 1B positions, including the student's own games | Leela's Chessformer swap (+100 Elo). Teacher labels about 100× cheaper than Stockfish at 75K nodes, and easier for a small network to learn | $30–50 | +50–150 Elo |
| Quantisation-aware training | Train with int8 or int4 weights, fitting 2–4× more parameters in the same bytes | Standard in on-device models | Low | Only if the real limit is file size or speed, not parameter count |
| Hyperparameter sweep | Learning rate, batch size, Muon settings, EMA decay, weight decay, warmup | Never swept; we inherited Pawn's settings | $3–5 | +0.5–1 pt |
| Policy-target temperature | Tune `POLICY_TAU` (now 0.02): how much weight Stockfish's 2nd–5th moves get | Softer targets carry more "dark knowledge"; never tuned | $1 | 0 to +1 pt |
| Filter by analysis depth | Train only on Lichess evaluations above a depth threshold, or weight by depth | Shallow cloud evaluations are noisier labels | $1 | Small |
| Hard-position oversampling | Weight tactical or high-error positions up (curriculum) | The model is weak on puzzles rated 2000+ | $1–2 | Small to moderate on hard bands |
| Full ChessBench bags | Extract full per-move action values (not the one-pair-per-position training split) | DeepMind trained on 15B action values | CPU time for extraction | Small at our size |

## B. Labels and training targets

| Idea | What | Why / evidence | Cost | Expected gain |
|---|---|---|---|---|
| Win/draw/loss value head | Predict 3 outcome probabilities instead of one score | Chessformer and Lc0 use it; better draw handling and a more honest win meter | $1 | Small; better value quality |
| 128-bin value head (HL-Gauss) | Classify the win chance into bins with Gaussian smoothing | DeepMind searchless model; "Stop Regressing" (2024) | $1 | Small |
| Moves-left head | Predict how many moves the game has left | Lc0 uses it to convert won positions faster | $1 + needs game data | Small; better endgame conversion |
| Deeper DAgger labels | Relabel at ≥1M nodes instead of 75K | Lichess cloud labels are deeper; DAgger may have taught shallower opinions | About 10× labelling CPU | Unclear; may unlock DAgger |
| More, larger DAgger rounds | 10–20M relabelled positions per round, mixed into a long main run | Round 2 gave +27 Elo from only 4M relabelled positions | $15–30 | +20–50 Elo if the trend holds |
| q head with mixed labels | Revisit the per-move value head with Lichess + ChessBench values | Phase 3: q-head play 71.8% vs policy 71.1% at 40M | Low | Small |
| Full legal-move values | Stockfish value for every legal move (MultiPV = all), not just the top 5 | Richer policy target; it's what DeepMind used | Expensive labelling | Small to moderate |

## C. Inputs

| Idea | What | Why / evidence | Cost | Expected gain |
|---|---|---|---|---|
| Attack maps, pins, checks | Per-square attacker and defender counts, pinned pieces, checking lines as extra inputs | Frees a tiny model from computing them; costs almost no parameters | $1 to test + browser engine code | 0 to +1.5 pts |
| Position history | Last 7 positions as extra input, blanked out 5% of the time in training | Chessformer +1.4 pts move-matching; Lc0 standard; learned repetition handling | Pipeline work: data must keep game context | Small; fixes repetition behaviour |
| Repetition and 50-move counters | Feed the repetition count and the half-move clock | Cheap substitute for history; the play page now uses a hand-written repetition rule | Low | Small; fewer drawn won games |
| Register tokens | 1–4 extra tokens for board-wide facts (material, king safety) | "Vision Transformers Need Registers" (2023); KataGo global pooling | $1 | Small |
| Mirror augmentation | Left-right mirror positions with no castling rights | A real symmetry of chess once castling is gone; free extra data | Low | Small |

## D. Architecture

| Idea | What | Why / evidence | Cost | Expected gain |
|---|---|---|---|---|
| Looped layers (tested, dropped) | Shared-weight middle block run 2–4×, with a random loop count in training | 20M, 2 seeds: run twice (`rec2`) +0.3 pts at −31% speed; 1–4 repeats (`recvar`) −2.3 pts and didn't use extra repeats. A 1M model gains nothing from recurrent depth (recur20 card) | Done | None at this size |
| Ray-visibility attention (done, adopted) | Exact occupancy-based relations (visible lines, x-rays split by blocker colour, knight, king, attacks) in attention | Gated keys: +2.8 pts and +42 Elo at 20M; +1.5 pts and +93 Elo at 180M (keys180, now the best model). Replacing GAB (`ray_nogab`): +2.4 pts, +43 Elo at 20M, 13% cheaper. Bias +1.7 pts but not confirmed in play; hard masks under +1 pt | Done | +1.5 pts, +93 Elo |
| Line refinement | The model refines its own top line over repeated passes (`refine`) | +1.5 pts and +57 Elo at 20M, but 4.3× training time | High | Worth retrying with 2 repeats and fewer line tokens |
| Move-geometry bias | Learned bias per move shape (from-to offset × piece type) in the policy head | The from-to head learns knight and diagonal shapes from scratch | A few thousand parameters | Small |
| Underpromotion handling | Explicit logits for promoting to knight, bishop or rook | Currently folded into queen promotions | Low | Tiny; correctness in rare positions |
| GAB tuning | Size of the board-shaped attention bias (templates, hidden size) | GAB was Chessformer's biggest single gain (+83 Elo); our sizes are inherited | $1–2 | Small |
| Width vs depth at 1M | For example 12 layers × 80 wide, or 6 × 112, instead of 8 × 96 | Never tested; tactics may favour depth | $2 | Unknown |
| Norm and activation tweaks | QK-norm, DeepNorm, Mish (Lc0) | Stability and speed more than strength | $1 | Small |
| Tied or factorised embeddings | Free parameters from input and output tables to spend on width | Standard trick in small LMs | Low | Small |

## E. Play-time improvements (no retraining)

| Idea | What | Why / evidence | Cost | Expected gain |
|---|---|---|---|---|
| One-step lookahead check | Score each legal move by running the model on the resulting position and reading the value head | About 30 extra forward passes per move; no longer strictly "no search" | Free | +100–200 Elo (guess) |
| Refutation check | With an autoregressive line model (ar arms trained 42–46% slower; dropped for now), query the opponent's reply to each top candidate and drop refuted moves | A step towards search; uses what the model learned from lines 2–5 | Free once that model exists | Unknown |
| Test-time mirroring | Average predictions over the position and its mirror (when no castling rights) | Cheap ensembling | 2× compute | Small |
| Learned draw handling | Replace the play page's hand-written repetition rule with history inputs | Cleaner behaviour | Comes with history | Small |

## F. Reinforcement learning

| Idea | What | Why / evidence | Cost | Expected gain |
|---|---|---|---|---|
| Self-play RL with a pull towards the starting model | Fine-tune on self-play outcomes, regularised towards the starting policy | Beyond Search-Imitation (2026): without that regulariser, self-play collapsed onto a single line of play; a puzzle-only control lost about 260 Elo | Moderate | Unknown; risky at 1M |
| RL against Stockfish opponents | Reward wins against Elo-limited Stockfish | Directly optimises the metric we report | Moderate | Unknown |

## G. Evaluation

| Idea | What | Why | Cost |
|---|---|---|---|
| More match games | About 3,000 games per model, or sequential testing that stops when the result is clear (SPRT) | Current ±15–20 Elo error hides +20-Elo gains | CPU only, about $2 per model |
| Wider opponent range | Add Stockfish 2500+, and anchor to Lichess bots or CCRL | Scores near 0.5 at 2200 compress the scale | Low |
| Move-diversity tracking | Monitor how varied the policy is after each fine-tune | Early warning of collapse onto one line | Free |
| Puzzle-by-theme breakdown | Accuracy by Lichess puzzle theme (fork, pin, mate-in-N) | Shows which tactics are missing | Free |

## H. Deployment

| Idea | What | Cost |
|---|---|---|
| WebGPU or WASM SIMD engine | Faster browser inference (now about 80ms a move in plain JavaScript) | A few hours |
| int8 browser weights | Halve the download (about 2MB → 1MB) | Low |
| Core ML / on-device MLX app | Native Mac and iPhone play | Moderate |

## Considered and rejected

| Idea | Why not |
|---|---|
| Graph attention networks | Attention over 64 squares already sees every square pair; GAT restricts that, it doesn't add to it |
| Kolmogorov–Arnold networks (KAN) | Fair comparisons favour plain MLPs; slower; we already use a learned SwiGLU gate |
| Mixture of experts | Adds parameters at fixed compute, the opposite of our constraint |
| Skill conditioning (Maia) | Targets human-like play, not strength |
| Linear 77-token board layout | Chessformer shows 64 square tokens are better |

## Sources

- [d3xvn/pawn](https://github.com/d3xvn/pawn)
- [Chessformer: A Unified Architecture for Chess Modeling](https://arxiv.org/abs/2605.19091)
- [Mastering Chess with a Transformer Model](https://arxiv.org/abs/2409.12272)
- [Lc0 blog: Transformer Progress (smolgen)](https://draft.lczero.org/blog/2024/02/transformer-progress)
- [Beyond Search-Imitation: Prior-Directed Exploration for Searchless Chess](https://arxiv.org/abs/2608.27757)
- [Less is More: Recursive Reasoning with Tiny Networks (TRM)](https://arxiv.org/abs/2510.04871)
- [Tracking vs. Deciding: The Dual-Capability Bottleneck](https://arxiv.org/abs/2603.29761)
- [Evidence of Learned Look-Ahead in a Chess-Playing Neural Network](https://arxiv.org/abs/2406.00877)
- Gloeckle et al., Better & Faster Large Language Models via Multi-token Prediction (2024)
- Ruoss et al., Grandmaster-Level Chess Without Search (DeepMind, 2024)
- Wu, Accelerating Self-Play Learning in Go (KataGo, 2019)
- Darcet et al., Vision Transformers Need Registers (2023)
- Farebrother et al., Stop Regressing: Training Value Functions via Classification (2024)
- Saunshi et al., Reasoning with Latent Thoughts: On the Power of Looped Transformers (ICLR 2025)
