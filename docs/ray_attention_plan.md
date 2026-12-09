# Ray-visibility attention: review and test plan

Status: planned, not launched. It runs after the best-line test results are reported.

Every model here is about 973K parameters, trained on 2M Lichess positions from the Phase 2 data.

## 1. Prior work

Nothing published does exactly this: exact line-of-sight relations computed from occupancy and routed
into a chess transformer's attention. The nearest work:

| Work | What it does | How it differs |
|---|---|---|
| [Chessformer](https://arxiv.org/abs/2605.19091) and Lc0 smolgen | A per-position attention bias generated from a compressed board (Pawn's GAB is the same idea) | Learned and low-rank: a mix of 16 fixed 64×64 templates, so it can't express one position's exact rays |
| [AlphaGateau](https://arxiv.org/abs/2410.23753) (NeurIPS 2024) | Graph network whose edges are legal moves, with attention over edges | The closest in spirit; it reports faster learning than a CNN in AlphaZero-style RL. It uses move edges, not visibility or x-rays, and isn't a square-token transformer |
| [Graphormer](https://arxiv.org/abs/2106.05234) (2021) | Learned attention bias per edge type and graph distance | The general recipe our soft-bias arm uses, here on the chess attack and visibility graph |
| [Evidence of learned look-ahead](https://arxiv.org/abs/2406.00877) (2024) | Finds Leela heads that move information along piece-movement patterns | Evidence that networks learn these relations themselves, which our diagnostic below confirms for Pawn |

So the idea is new for chess transformers, but it isn't novel as a technique: it is edge-type
attention bias on a hand-built board graph.

## 2. Diagnostic: what the Phase 4 model already does

I measured attention on 2,000 validation positions, using exact relations from
`pt/relations.py`. That file's attack relation matches python-chess on 5,903 of 5,903 pieces.

**Lift** is the attention mass a head puts on a relation divided by that relation's share of square
pairs; 1.0 means no preference.

| Relation | Share of pairs | Best head's lift |
|---|---|---|
| Visible on a rank or file | 13.2% | 5.1–6.6× in every layer |
| Visible on a diagonal | 9.4% | 3.3–8.7× |
| X-ray on a rank or file | 5.7% | 1.8–4.5× |
| X-ray on a diagonal | 3.1% | 2.4–5.5× |
| Knight's move | 8.2% | up to 10.9× (layers 4, 7, 8) |
| King-adjacent | 10.3% | 4.7–8.0× |
| Attacked by the piece on the other square | 2.1% | 5.9–10.8× |

**Line heads:** about 10 of the 64 heads put 95–100% of their attention on squares along the same
line.

| Measure, within those heads | Model | Chance |
|---|---|---|
| Attention on visible squares rather than squares behind 2+ blockers | 0.95–0.99 | 0.85 |
| Attention on single-blocker x-ray squares rather than squares behind 2+ blockers | 0.73–0.87 | 0.68 |

What this means:

- **The premise is only half right.** The model does learn line of sight, precisely, without help.
  GAB is blurry, but content attention plus the relative-position bias resolve the rays.
- **The cost is heads and depth.** About 15% of heads do line routing, and sharp line heads only
  appear from layer 3. Exact relations from layer 1 would give the composition (pinned piece →
  defends square → tactic) two more layers, and would free those heads.
- **X-rays are the weak spot.** They are learned much less precisely than visibility, and pins,
  skewers and discovered attacks are x-ray relations.
- **Expected gain is modest:** 0 to +1 puzzle point overall, more in the 2000+ bands if it works.
  It's worth the cheap test, not a big bet.

## 3. Critique of the design and changes made

**Masks versus biases.** Hard masks remove capacity: a visible-only head can never look past a
blocker or attend globally, and the model already builds such heads itself. Learned per-relation
biases are strictly more general. They cost about 800 parameters, start at zero (identical to the
baseline at initialisation), and can grow large enough to act as masks. Main arm: soft biases. Hard
masks stay as one arm to test whether a forced structure beats a learned one, but only in layers
1–4, where the model would otherwise spend effort building them.

**Content-blind biases are a known limitation.** The same rank relation matters to a rook and not
to a bishop. A per-relation bias can't tell them apart; content attention has to. Improvement: a
relation-aware keys arm, where the logit for each relation adds q·e(layer, head, relation)
(Shaw-style). The query piece then decides whether a relation matters. Cost: about 8K parameters.

**The relation set changes:**

- **Split rays by direction type.** Rank/file and diagonal rays become separate relations, because
  a rook and a bishop use different lines.
- **Split x-rays by blocker colour,** relative to the side to move. An enemy blocker gives a pin or
  skewer; our own blocker gives a discovered attack. Together with the direction split that makes 4
  x-ray relations. This is the cheapest way to separate the tactics the proposal targets.
- **Add piece-aware attack relations:** "attacks" and "attacked by" (exact attack maps as pairwise
  edges, including pawns). The diagnostic shows the model already wants these.
- **Drop x-rays with 2 or more blockers.** They're rarely tactical, and the relative-position bias
  already covers raw geometry.
- **Final set, 10 relations:** visible rank/file, visible diagonal, 4 x-rays, knight, king-adjacent,
  attacks, attacked by.

**Which layers.** Soft biases go in all 8 layers with separate weights, so each layer chooses. Masks
go in layers 1–4 only.

**Interaction with GAB and the relative-position bias.**

- **Relative-position bias:** this is static geometry, so visibility = that geometry plus occupancy.
  The relations add what it lacks and don't replace it. Keep it.
- **GAB:** this is 170K parameters (17% of the model) spent on a low-rank approximation of exactly
  these board-dependent relations. If exact relations do its job, it can go, freeing 170K
  parameters for width. Phase 1 found that replacing GAB with only the static relative bias cost
  0.5 points, so this is a real test, not a formality.
  - New arm: relations replace GAB, width 96 → 104, about 933K parameters, at or under the
    baseline.

## 4. Threat tokens: deferred

| Concern | Detail |
|---|---|
| Cost | The opponent has about 35 legal moves on average (up to 218), so 64 tokens become about 100–128: 2.5–4× the attention cost and about 1.7× the step time |
| Redundancy | "Attacked by" already gives every square the opponent's current attacks. Most legal moves are quiet and add noise |
| The real value | A fork or discovered threat is a property of the position after the opponent's move. A token for that move can't see the squares it would attack next without computing them, so plain move tokens don't deliver it |
| Pipeline | Needs opponent-move generation in data prep and in the browser, and null-move edge cases when in check |

**Better variant, if relations pay off:** exact tactical square features computed from the same
relation machinery: pinned to king, hanging (attacked and undefended), attacked by a lower-value
piece, giving check. These cost a few input features and no extra tokens. Test that before threat
tokens. Threat tokens, if ever, should be captures and checks only (at most about 10 tokens).

## 5. Test batch (next cheap batch)

The setup is identical to Phase 2: `train_000.npz`, 2M positions, the best config
(`--heads 8 --rel-bias --legal-mask --pad-heads`), seeds 0 and 1.

**Baseline:** reuse `lines_base_s0` and `lines_base_s1` from tonight's best-line batch. It's the same
data (byte-identical to Phase 2) and the same config. Re-run it only if the code path changes.

| Arm | Flags | Added params | Question |
|---|---|---|---|
| R1 Soft relation bias | `--rel-graph bias` | about 0.6K | Do exact relations help at all? |
| R2 Hard masks, visible only | `--rel-graph mask --rel-mask vis:2 --rel-mask-layers 4` | 0 | The proposal's arm 2 |
| R3 Hard masks, visible + x-ray | `--rel-graph mask --rel-mask vis:2,xray:1 --rel-mask-layers 4` | 0 | The proposal's arm 3: do forced x-ray heads help pins and skewers? |
| R4 Relation-aware keys | `--rel-graph keys` | about 8K | Does letting the query piece gate each relation beat a plain bias? |
| R5 Relations replace GAB | `--rel-graph bias --no-gab --dim 104` | −40K net | Can exact relations replace GAB and turn its parameters into width? |

That's 10 runs, two at a time on one GPU: about 45–50 minutes and about $1–1.5 on spot.

**What to read, per arm, with both seeds:**

1. Puzzle accuracy overall and by rating band, focused on 1600–2000, 2000–2400 and 2400+.
2. Accuracy by Lichess theme: pin, skewer, discoveredAttack, xRayAttack, fork, hangingPiece, plus
   mateIn1 and mateIn2 as controls. Themes are joined from the Lichess puzzle database by puzzle ID.
   Each arm's per-puzzle results are saved, so arms are compared puzzle by puzzle with a McNemar
   test. Theme subsets have only hundreds of puzzles, so per-seed noise is large.
3. Validation move accuracy and loss.
4. Training speed in positions per second, to price the relation computation.
5. The diagnostic above, re-run on the winner: do fewer heads do line routing (freed capacity), and
   are x-ray precision and the depth at which they appear better?

**Decision rule:**

- **Promote an arm** to a 20M-position confirmation if either:
  - it gains at least 0.7 points overall with both seeds positive; or
  - it gains at least 2 points in the 2000+ bands combined with no overall loss, and the pin, skewer
    and discovered-attack themes move the same way.
- **R5 succeeds** if it holds within 0.3 points of baseline. That alone frees 17% of the parameter
  budget.

## 6. Implementation plan

1. **`pt/relations.py`** (written and tested). Changes still to make:
   - split x-rays by blocker colour (one more einsum over own and opponent occupancy);
   - add a test against python-chess pins (`board.is_pinned`) and x-rays.
2. **`pt/model.py`.**
   - Config gains `rel_graph` ("none", "bias", "keys", "mask"), `rel_mask` (e.g. "vis:2,xray:1")
     and `rel_mask_layers`.
   - Relations are computed once per forward from `boards`: (B, 10, 64, 64), in bf16 on the GPU.
   - **bias:** per block, a zero-initialised (heads, 10) table, applied with
     `einsum('brij,hr->bhij')` and added to GAB + relative bias.
   - **keys:** per block, a zero-initialised (heads, 10, head_dim) table E. Compute
     `qe = q @ E^T` (B, h, 64, 10), then `einsum('bhir,brij->bhij', qe, rel)`.
   - **mask:** for the designated heads in the first `rel_mask_layers` blocks, add −inf outside the
     relation, always allowing the square itself.
   - Square-token routes only, so the best-line move tokens are unaffected.
3. **`pt/train.py`:** the flags above, plus `--save-puzzles` writing per-puzzle results for the
   McNemar and theme analysis.
4. **Tests:**
   - Zero-initialised bias gives output identical to the baseline.
   - Every masked row keeps at least one allowed key.
   - CPU end-to-end run for each arm.
   - A speed benchmark.
5. **Theme map:** download the Lichess puzzle database once and write a PuzzleId → themes map for
   the 10K benchmark puzzles, under 1MB, shipped with the code.
6. **Browser and MLX:** only for a winning arm, about 40 lines each:
   - a 64×64×64 "between" table;
   - occupancy counts;
   - the attack relation;
   - the per-layer bias.

**Cost:** about 1.5 hours of code and tests, then about 50 minutes and $1–1.5 of GPU. It launches
after the best-line results are in and reported.
