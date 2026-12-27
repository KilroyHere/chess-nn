# chess-nn

Searchless chess transformers: each move comes from one forward pass over the board, with no tree
search. A 9M-parameter model plays at 2459 Elo, close to DeepMind's searchless 9M (2474), and at 2912
with tree search; a sub-1M model plays at 2347.

**[Play them in your browser, and look inside →](https://aryanpatel.net/chess-nn/)** · [The story of the project](https://aryanpatel.net/chess-nn/story.html)

[![The site: the board on the left shows the 9M model's last-layer attention, 89% on an attacked queen; the right panel holds the controls and a diagram of the network's stages.](docs/img/site.jpg)](https://aryanpatel.net/chess-nn/)

## Results

Measured against Stockfish 19:

| Model | Parameters | One pass | Top-5 lookahead | MCTS, 128 simulations |
|---|---|---|---|---|
| `n9_full_ema` | 8,661,747 | **2459** (2430–2488) | 2574 (2541–2607) | 2912 (2879–2947) |
| `l1long_d14_ema` | 981,889 | **2347** (2319–2375) | 2454 (2425–2484) | 2819 (2788–2850) |
| DeepMind 9M ([searchless_chess](https://github.com/google-deepmind/searchless_chess)), same protocol | 8,954,240 | 2474 | — | — |

Elo is on Stockfish's limited-strength scale (levels 1900/2200/2500, plus 2800 for MCTS; 50 ms per
move; 150 book openings × both colours; maximum-likelihood fit with 95% intervals). Head-to-head over
300 games, the 9M model loses to DeepMind's 9M by 33 Elo (−55 to −10) with one pass each, and beats it
by 58 (+35 to +83) with top-5 lookahead.

## What is in the models

- **Input:** 64 square tokens from the side to move's view, plus castling and en-passant.
- **Body:** pre-norm transformer with SwiGLU; attention bias from piece relations on the board
  (`--rel-graph keys`).
- **Heads:** bilinear from-to policy (4,096 logits); value head. The 9M model predicts win/draw/loss.
- **Training:** Lichess's Stockfish evaluations (254M positions), Muon + AdamW, EMA weights, and
  knowledge distillation from a 4M teacher (80% teacher / 20% Stockfish move targets).
- **9M:** 13 layers × 256, picked by a pre-registered pilot of five variants at 20M positions each.
- **1M:** 14 layers × 80, the best of a $150 search over depth, width, distillation and data reuse.

Full records: [`experiments/n9/LEDGER.md`](experiments/n9/LEDGER.md) (9M) and
[`experiments/goal150/LEDGER.md`](experiments/goal150/LEDGER.md) (1M).

## What is inside them

An interpretability study of the 9M model (all 104 attention heads, the MLPs, thousands of positions;
CPU only) found, among other things:

- **It is told the geometry, and leans on it.** Exact board relations (attacks, lines, pins) bias every
  attention layer; without them, agreement with Stockfish's move falls from 56.5% to 16.9%.
- **Layer 1 is a lookup table.** Its two key heads can be replaced by a fixed (square, piece) table at a
  cost of 0.5 points.
- **A piece-in-danger head, mostly for the queen.** Last-layer head 5 attends to the own queen 50% of the
  time when it is attacked, 10% when it is safe, and raises queen moves. The 1M model has the same head.
- **Decisions collect on the destination square** of the chosen move, not on the piece that moves.
- **Found, then dropped.** In 62% of failed puzzles the right move was the favourite at some middle
  layer, and 45% of those are lost in the last two layers. The last MLP is the largest single cause, yet on
  ordinary positions it is a useful check: it raises sound sacrifices and lowers unsound ones.
- **It weighs the opponent's reply, through a circuit we can trace.** Early heads mark danger on the square
  where the reply would land; later heads read that mark from each square a move could land on. Quiet replies
  (no capture, no check) are marked more faintly, though in our test the 9M finds 92% of them one move later.
  Tree search helps with what one pass misses (puzzle first moves 89.8% → 99.0%).

Paper-style write-up of the reply circuit: [`experiments/interp/paper/PAPER.md`](experiments/interp/paper/PAPER.md).
All findings: [`experiments/interp/PHASE_A_REPORT.md`](experiments/interp/PHASE_A_REPORT.md). The site's
“What's inside” tour shows five of these on the board.

## What did not work

Every experiment had its success rule written down before it ran, and the failures are kept:

- **Teaching it to think before it moves** (same 9M-size network, 20M positions): refinement over
  imagined lines gave +29 Elo; predicting future boards, masked diffusion over future moves (two
  recipes) and training-free recirculation did not beat one pass.
  [`experiments/diff20/RESULTS.md`](experiments/diff20/RESULTS.md),
  [`experiments/recirc/RESULTS.md`](experiments/recirc/RESULTS.md)
- **For the 1M model:** a stronger teacher (+7), learning from its own search (−10), on-policy
  distillation (−3), training past 3 passes (+4), averaging two runs (broken).

## Play it

**Live: [aryanpatel.net/chess-nn](https://aryanpatel.net/chess-nn/).** [`site/`](site/) is a static page
where you play either model in the browser (ONNX Runtime Web; WebGPU when available, WebAssembly
otherwise) with one pass, top-5 lookahead or 128-simulation MCTS. Beside the board, a diagram of the
network is the lens selector: board tokens, the told relations, attention and the move after each layer,
the policy, the value, the search tree, and 1M vs 9M, each drawn on the board for the current position.
A guided tour walks through five findings, a chart covers the experiments, and
[`story.html`](site/story.html) tells the project's history with its costs. To run it locally:

```bash
cd site && python3 -m http.server 8000   # then open http://localhost:8000
```

The browser models are exported with `tools/export_onnx.py` (float16 weights; the script checks the
export against PyTorch). The workflow in `.github/workflows/pages.yml` publishes `site/` to GitHub Pages.

## Use

```bash
pip install torch numpy python-chess safetensors
```

```bash
PYTHONPATH=. python -m pt.play weights/n9_full_ema --levels 1900 --games 10 --stockfish /path/to/stockfish
```

Add `--lookahead 5` for top-5 lookahead or `--mcts 128` for tree search. Weights and their configs are
in [`weights/`](weights/README.md).

## Layout

| Path | What |
|---|---|
| `pt/` | Model, training, engines (one pass, lookahead, MCTS), matches, data tools |
| `site/` | The browser page: play either model, live analysis, the tour and the story |
| `pawn/board.py`, `prep.py` | Board encoding and Lichess data prep |
| `weights/` | Final checkpoints |
| `experiments/` | Ledgers, run registry, results and budget; `interp/` the interpretability study |
| `infra/aws/` | Spot-instance launchers and the command file of every batch |
| `tools/` | Launch, monitoring and analysis scripts |
| `docs/` | Earlier write-ups and plans |

## Credits

- **[Pawn](https://github.com/d3xvn/pawn)** by Deven Joshi (MIT): this project began as a fork. The
  board encoding (`pawn/board.py`, unchanged), the data prep (`prep.py`, extended), the core
  architecture and the training recipe come from it. Its license is kept in [`LICENSE`](LICENSE).
- **[Grandmaster-Level Chess Without Search](https://arxiv.org/abs/2402.04494)** (Ruoss et al.,
  DeepMind): the puzzle benchmark, the ChessBench data used in early phases, and the 9M model used
  as an opponent.
- **[Chessformer](https://arxiv.org/abs/2605.19091)** (Leela Chess Zero / Maia): the Geometric
  Attention Bias in the original architecture and the 4M teacher. The final 1M and 9M models
  dropped it after ablations.
- **[Lichess evaluation database](https://database.lichess.org/#evals)** (CC0): all training
  positions.
- **[Stockfish](https://stockfishchess.org/)**: the evaluations behind the data, and the opponent in
  every rating.
- **Site:** chess pieces by Colin M.L. Burnett (BSD/GPL/GFDL); move rules by
  [chess.js](https://github.com/jhlywa/chess.js) (BSD-2-Clause, `site/js/vendor/`); models run with
  [ONNX Runtime Web](https://onnxruntime.ai/) (MIT).

## License

MIT; see [`LICENSE`](LICENSE).
