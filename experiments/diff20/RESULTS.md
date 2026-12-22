# DIFF20 results (interim: games of the diffusion arms still running)

Design and decision rules: `DESIGN.md` (with its pre-launch amendment). Code and CPU checks:
`IMPLEMENTATION.md`. All arms: 13 × 256, no GAB, keys, WDL, KD 0.8, 20M positions from `lichess_l` 000–009,
seed 0. Validation on Lichess val with lines (EMA weights); puzzles: 10,000 Lichess puzzles.

## Training (2026-12-22, two spot L40S boxes, g6e.2xlarge for lack of g6e.xlarge capacity)

| Arm | Training speed | Val policy loss | Agrees with Stockfish | Line reply accuracy | Puzzles |
|---|---|---|---|---|---|
| B0 one pass (`n9_nogab`, 9M pilot) | 8,839 pos/s | 1.370 | 58.5% | – | 81.7% |
| R refine | 3,120 | 1.355 | 59.2% | 42.1% | 82.8% (2 / 3 / 6 passes: 81.7 / 82.8 / 82.8) |
| RW refine + world model | 3,140 | 1.355 | 59.2% | 42.5% | 82.7% (81.4 / 82.7 / 83.2) |
| D diffusion | 5,980 | 1.440 at T = 1 (1.456 at T = 2) | 56.4% at T = 1 (56.1% at T = 2) | 38.8% | T = 1 / 2 / 4 / 8: 77.8 / 77.5 / 77.1 / 76.9 |
| DW diffusion + world model | 5,890 | 1.436 at T = 1 (1.451 at T = 2) | 56.4% at T = 1 (56.1% at T = 2) | 39.6% | 78.0 / 77.6 / 77.5 / 77.1 |

- Diffusion puzzles read with the main line's first-move token instead of the policy head: D 77.0 / 76.9 /
  76.7 / 76.5, DW 77.1 / 77.2 / 77.1 / 76.8 (T = 1 / 2 / 4 / 8). The first-move token agrees with Stockfish
  56.1% of the time, the same as the policy head.
- World model, accuracy on the squares whose piece changes, 1 / 2 / 3 plies ahead along the main line:
  RW 52.1 / 40.0 / 34.8%, DW 60.9 / 51.2 / 41.8%. DW's targets are easier in training because some future moves
  are shown.

## Games (protocol v2: Stockfish 19 at 1900/2200/2500, 50 ms per move, 900 games, MLE with 95% interval)

| Arm | Setting | Elo |
|---|---|---|
| B0 | one pass | 2367 (2339–2395), 9M pilot |
| R | 3 passes | **2396 (2368–2425)** |
| RW | 3 passes | **2386 (2358–2414)** |
| D, DW | T = 1, 2, 4, 8 and `--no-commit-first` at 2, 4, 8 | running (batch `d20gb`) |

## Reading so far (rules are judged on the games)

- **Refinement holds up without GAB:** R is +29 over the one-pass baseline at 20M positions, about the
  9M pilot's refinement gain with GAB (+49 over its own baseline; the two intervals overlap).
- **The world model does not help refinement:** RW is −10 against R in games and equal in validation.
  Puzzles at 6 passes are +0.4 points, within noise.
- **Diffusion as implemented is worse than one pass, before any denoising.** At T = 1 the network is a plain
  one-pass model with masked line tokens, yet it is 2 points below B0 in agreement and 4 points below in
  puzzles, and more steps lower puzzles slightly. The likely cause is the risk recorded before launch: the
  board's policy and value are trained on passes where true future moves are visible (each line token is shown
  with probability 1 − t), so the policy learns to lean on the answer it is shown. That costs it as a plain
  player and makes it copy its own earlier guesses at play time. The games will say whether the
  `--no-commit-first` setting recovers any of it.
- If the games confirm this, the fix is a training change, not a re-reading of this pilot: train the board's
  policy and value only on a pass where nothing is shown (t = 1), or never show first moves in training, as a
  new arm.
