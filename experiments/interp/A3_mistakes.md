# A3. Mistakes and overthinking

**Questions.** Where does the 9M model go wrong, and what does a mistake look like inside it? Does it find the
right move in a middle layer and then drop it ("forgotten puzzles", Sandmann et al. 2025), or never find it?
Does it, as Dubray (2026) reports for the original Pawn, underweight the opponent's reply?

**Answers.**
1. **One-pass mistakes are rare on ordinary positions and concentrated on moves whose point lies in a
   consequence.**
   - Validation positions: 2.8% of moves lose ≥10 points of win probability, though the model matches
     Stockfish's exact move only 60% of the time.
   - Puzzles: the first move fails in 0.9% of puzzles with motifs visible on the board, against 17.1% with
     motifs that need a move's consequence. The gap holds in every rating band below 2000.
2. **Found then discarded is common, but partly ordinary mind-changing.** The tuned lens shows the right
   move as the network's top choice at some middle layer:
   - 62% of puzzle first-move failures (41% of validation mistakes), against ~6% for a random other legal move.
   - Against the matched control, the runner-up of a correctly played position ranked the same:
     70% vs 37% (puzzles, right move ends 2nd), 57% vs 43% (validation).
   The network changes its mind between layers a lot even when it ends up right. Losing a move it had on top
   is still clearly more frequent in its mistakes, especially in tactics. Only 4% (puzzles) and 12%
   (validation) of mistakes are "never found", i.e. never in the top 3 at any layer.
3. *Overturned 2026-12-27 by [A14](A14_reply_test.md): when the reply decides whether the move is good, the network does use it.*
   **The opponent's reply: the network knows it one ply later but does not use it when choosing.** After its
   own mistake, the network playing the opponent finds Stockfish's refutation 78% of the time; after a correct
   move the comparable figure is 61%. Its value head, however, is too optimistic about its own move: it gives
   the opponent 0.53 expected score where Stockfish gives 0.62, against an error of 0.00 after correct moves.
   That supports Dubray's claim with a mechanism. The refutation is computable by this network, but a single
   pass from the earlier position does not combine "my move" with "their best answer". Search supplies
   exactly that: 128-simulation MCTS raises the puzzle first-move rate from 89.8% to 99.0%.

Code: `tools/mistakes.py` (stages; Stockfish 16 at depth 12 where needed), `tools/mistakes_report.py`
(tables + catalogues), `tools/mistakes_control.py` (matched control). Results: `mistakes_n9.json`,
`mistakes_control_n9.json`.

**Catalogues for Phase B (one row per position):**
- `mistakes_n9_val.csv`: 10,000 `test` validation rows: FEN, model move, Stockfish move, loss, class, source,
  and the per-layer tuned-lens rank of the right move where read.
- `mistakes_n9_puzzles.csv`: all 10,000 puzzles: fixed `dev`/`test` split by PuzzleId hash, rating, themes,
  the solver's first position, solution, model move, first-move and full-line results, policy probability and
  rank of the solution, and per-layer tuned-lens ranks where read.

## Definitions

- **Win probability:** Lichess's centipawn curve (`pawn/board.cp_to_wp`).
- **Loss:** wp(best move) − wp(model's move). Both values come from the validation file's deep Lichess-cloud
  lines when both moves are among them (13.5% of positions), else from Stockfish 16 at depth 12 on both child
  positions (26.4%). They are 0 when the model plays Stockfish's move (60.1%).
- **Classes:** *mistake* ≥ 0.10, *inaccuracy* 0.03–0.10, *ok* below.
- **Puzzles:** DeepMind's 10,000 Lichess puzzles, themes joined from the Lichess puzzle database (9,995
  matched). The "first move" is the solver's first move after the opponent's setup move.
- **Layer reading:** a tuned lens (one affine map per layer onto the final residual, trained on 2,000 `dev`
  positions for 600 steps to match the final policy), next to the logit lens. A move is "top at layer *l*"
  if it is the argmax over legal moves of that layer's lens policy.

## 1. The catalogue

**Validation (10,000 `test` positions):** ok 89.8%, inaccuracy 7.4%, mistake 2.8%. Mistake rate by
situation:

| Split | Mistake rate |
|---|---|
| opening/middlegame (n 7,765) vs endgame (2,235) | 3.2% vs 1.7% |
| model's move is a capture (2,078) / quiet (6,845) / check (1,077) | 3.5% / 2.6% / 3.0% |
| side to move in check (801) vs not | 1.2% vs 3.0% |
| Stockfish's evaluation: balanced / winning / losing | 3.1% / 3.0% / 1.0% |

**Puzzles.**
- **Scores:** solved 85.5% (DeepMind protocol, full line); first move right 90.7%.
- **By rating band:** 800–1199 97.6%, 1200–1599 93.6%, 1600–1999 83.9%, 2000–2399 59.8%, 2400–2799 26.5%.
- **Hardest themes** (n ≥ 100, first-move failure): clearance 27%, sacrifice 24%, attraction 22%,
  very long 19%, quiet move 17%, intermezzo 16%, exposed king 16%, defensive move 16%, pin 15%.
- **Easiest themes:** back-rank mate 0.6%, attacking f2/f7 0.8%, hanging piece 1.6%, opening 1.6%,
  mate 2.2%, mate in 2 2.8%, fork 6.4%.

**Visible vs consequence (the Dubray split; the theme lists were fixed before looking at the results):**
- *Visible on the board now:* hangingPiece, mateIn1, capturingDefender, trappedPiece.
- *Needs a move's consequence:* defensiveMove, quietMove, zugzwang, intermezzo, deflection, attraction,
  clearance, interference, xRayAttack.
- Puzzles carrying themes from both lists are excluded.

| Rating band | Visible: first-move failure (n) | Consequence: first-move failure (n) |
|---|---|---|
| < 1200 | 0.1% (1,567) | 6.7% (240) |
| 1200–1599 | 0.6% (490) | 10.4% (501) |
| 1600–1999 | 2.8% (142) | 13.1% (549) |
| 2000–2399 | 24% (41) | 25% (518) |
| ≥ 2400 | 18% (11) | 32% (246) |
| all | 0.9% (2,251) | 17.1% (2,054) |

## 2. Inside a mistake: found then discarded, or never found?

**Tuned lens** (logit lens in `mistakes_n9.json`, same picture):

| Group | n | Right move top-1 at a middle layer | Never in top 3 at any layer | Final move becomes top and stays (median layer) |
|---|---|---|---|---|
| validation mistakes | 282 | 41% | 12% | 11 |
| validation, correct (control) | 1,000 | (it is the final move) | 0% | 6 |
| puzzle first-move failures | 927 | 62% | 4% | 10 |
| puzzle first-move successes | 1,500 | (it is the final move) | 0% | 2 |

Base rate: a given other legal move is top-1 at some middle layer in 6% of mistake positions (3–10% across
groups).

**Matched control** (`mistakes_control_n9.json`). The right move in a mistake usually ends as the network's
second or third choice, and near-best moves flip-flop. So we compare it with the move of the same final rank
in correctly played positions:

| Final rank of the move | Mistakes: right move top-1 at a middle layer | Correct positions: the move at that rank top-1 at a middle layer |
|---|---|---|
| 2, validation | 57% (n 140) | 43% (n 956) |
| 3, validation | 33% (n 57) | 22% (n 919) |
| 2, puzzles | 70% (n 610) | 37% (n 1,500) |
| 3, puzzles | 54% (n 175) | 17% (n 1,486) |

The difference is significant for validation rank 2 (z ≈ 3.1) and large for puzzles.

**Reading.** When the network fails a tactic, it has usually had the solution on top somewhere in the
middle of the stack. In the matched comparison that happens about twice as often as for an ordinary runner-up.
Mistakes also settle late: the final move becomes top for good at layer 10–11, against layer 2 (puzzle
successes) or 6 (validation positions it gets right). The tuned lens is trained to predict the *final*
output, which biases it against showing a different middle-layer winner, so these rates are if anything
conservative.

## 3. The opponent's reply

For positions after the model's own move (the opponent to move), Stockfish's best reply (depth 12) is set
against what the same network does as the opponent:

| Positions after… | n | Network as opponent plays Stockfish's reply | …in its top 3 | Opponent's expected score: Stockfish | …network's value head | Value head flags "opponent clearly better" when Stockfish does |
|---|---|---|---|---|---|---|
| the model's validation mistakes | 282 | **78%** | 98% | 0.62 | **0.53** | 59% |
| the model's correct moves (control) | 274 | 61% | 87% | 0.46 | 0.45 | 88% |
| the model's puzzle first-move failures | 927 | 71% | 93% | 0.60 | 0.54 | 64% |

The refutation is *easier* than an average move for the network to find, because it is usually forcing.
The value head nonetheless underrates the opponent after the network's mistakes by 6–9 points of expected
score, while it is unbiased after correct moves. The one-pass policy and the value of the resulting position
share this blind spot. The policy one ply later does not have it.

## 4. Search overturns

PUCT with 128 simulations (`pt/mcts.py`, default settings):
- **400 validation positions:** it changes the one-pass move in 8.3%. When it does, its move is Stockfish's
  best or within 3 points in ≥70% of cases (a lower bound: moves outside the stored lines count as unknown).
  It overturns 5 of the 7 one-pass mistakes in this sample.
- **400 puzzles:** the first move rises from 89.8% to 99.0% right; the search overturns 9.5% of moves.
- **Top-5 one-ply value lookahead on the 282 validation mistakes:** changes the move in 41% and gives
  Stockfish's best or a move known to be within 10 points in ≥28%.

## Caveats

- Stockfish 16 at depth 12 is weaker than the Lichess-cloud analysis it stands in for. The 26% of losses
  computed with it are noisier, but both moves are scored by the same engine.
- 2.8% mistakes is 282 positions: rates by subgroup have wide intervals (e.g. ±2 points at n 1,000).
- The tuned lens is one choice of read-out. "Top at a middle layer" says what that read-out would play, not
  that the network represents a decision there.
- "Visible" vs "consequence" uses Lichess's crowd-sourced themes; the high-rating "visible" bands are small
  (n 41 and 11).
- MCTS overturns on validation positions rest on few mistakes (7); the puzzle numbers are the firmer ones.
