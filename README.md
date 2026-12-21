# chess-nn

Searchless chess transformers: each move comes from one forward pass over the board, with no tree
search. Two final models, measured against Stockfish 19:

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

## Play it

[`site/`](site/) is a static page where you play either model in the browser (ONNX Runtime Web; WebGPU
when available, WebAssembly otherwise), with one pass, top-5 lookahead or 128-simulation MCTS, and the
model's candidate moves and win/draw/loss estimate shown live. Its "Inside one move" section shows, for
the same position, the move the network favours after each layer, its attention maps per layer and
head, and the piece relations that bias that attention. To run it locally:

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
| `site/` | The browser page: play either model, live analysis |
| `pawn/board.py`, `prep.py` | Board encoding and Lichess data prep |
| `weights/` | Final checkpoints |
| `experiments/` | Ledgers, run registry, results and budget |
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
