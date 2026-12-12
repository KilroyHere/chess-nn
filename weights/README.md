# Model weights

Load with `pt.model.load("weights/<name>")` (reads `<name>.safetensors` + `<name>.json`). Elo is
protocol v2 (Stockfish 19 UCI_LimitStrength 1900/2200/2500, 50 ms/move, 150 book openings × both
colours; see `experiments/goal150/LEDGER.md`).

| File | Params | Role | One-pass Elo (95% CI) |
|---|---|---|---|
| `l1long_d14_ema` | 981,889 | **Final model** (< 1M): 14 layers × 80, 1.27B positions, KD from T4 | **2347 (2319–2375)**; top-5 lookahead 2454; MCTS-128 2819 |
| `l1_d14_ema` | 981,889 | Same recipe, 762M positions (3 passes); ties the final model | 2343 (2316–2371); MCTS-128 2830 |
| `t4_ema` | 3,989,561 | 4M distillation teacher (10 layers × 192, GAB) | 2422 (2394–2451) |
| `keys180_final` | 980,841 | Starting point of the $150 goal (180M positions, no KD) | 2279 (2252–2307) |
| `pawn-1m` | ~0.94M | Original Pawn release (MLX-converted) | not on protocol v2 |

Play: `python -m pt.play weights/l1long_d14_ema --levels 1900 --games 10` (add `--mcts 128` for tree search).
