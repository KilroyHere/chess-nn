# DIFF20: implementation and CPU checks

Date: 2026-12-22. Implements `DESIGN.md` (the spec). Nothing has been launched on AWS and nothing is committed;
the diff is in the working tree for review.

## What was built

| File | Change |
|---|---|
| `pt/world.py` (new) | `apply_moves(boards, line, plies)`: future boards along a line, vectorised in torch, root frame. |
| `pt/model.py` | `Config.world_plies`, `Config.steps`, `Config.diff_schedule`; `line_mode="diffuse"`; world-model head; `Pawn.denoise`. |
| `pt/train.py` | `--world-plies`, `--world-weight`, `--line-mode diffuse`, `--steps`, `--diff-schedule`, `--eval-steps`; `diffusion_noise`, `diffusion_loss`, `world_loss`; validation and log fields. |
| `pt/engine.py` | `Engine(..., steps=None, use_line=False)`. |
| `pt/play.py` | `--steps`, `--use-line` (recorded in the JSON). |
| `tests/test_world.py` (new) | Check 1 (future boards vs python-chess). |
| `tests/test_model_options.py` | RW / D / DW arms added to the forward/backward check; diffuse plays at T = 1, 2, 4, 8; T = 1 equals the fully masked pass. |
| `infra/aws/batches/diff20_a_cmds.sh`, `diff20_b_cmds.sh` (new) | The four arms (not launched). |

### World model (arms RW, DW)

- **Targets** (`pt/world.py`, computed in `train.losses` on the device, no data changes): the main line
  `lines[:, 0, :K]` is applied to the root-frame board. The board stays in the **root frame** after every ply:
  root-frame squares, ids 1-6 for the root side to move, 7-12 for the opponent, whoever is to move. Root-frame
  move indices of either side apply directly (prep.py writes both sides' moves in the root frame). Captures,
  castling (king moves two files: h-rook to f, a-rook to d, same rank), en passant (pawn moves diagonally to an
  empty square: the pawn on the from-rank, to-file is removed) and promotion (to a queen) are handled.
- **Masking:** a ply has no target from the first move that is -1 or does not look legal (no piece of the side
  to move on the from-square, or a piece of that side on the to-square). Later plies are masked too.
- **Under-promotions** cannot be expressed by from/to indices; they are applied as queen promotions. On
  Lichess val, 31 of 119,991 main lines (51 of 251,035 lines over all PVs) contain an under-promotion whose
  continuation is only legal with the under-promoted piece; their targets after that ply are wrong by one piece.
  Negligible; not masked.
- **Head:** `wm_norm` (RMSNorm) + `wm_head = Linear(d, K * 13)` on the 64 square tokens; 13-class cross-entropy
  per square, averaged over squares, valid plies and passes. Training-only (`count_params(play_only)` leaves
  `wm_*` out; play never computes it). d + 13K(d + 1) parameters: 10,279 at d = 256, K = 3.
- **Refine (RW): predicted after every core repeat** (like the refine logits, from the residual after the
  repeat), loss averaged equally over repeats; validation accuracy reported for the last repeat.
  **Diffuse (DW):** predicted from the residual after the last block of the (single) training pass; in
  validation from the last denoising pass.
- **Weight:** `--world-weight 1.0` (DESIGN.md leaves it open). The loss is a per-square mean, dominated by
  squares that do not change, so its gradient is small; 1.0 is the natural first choice. Train world loss at
  300 steps of the tiny test model is ~0.37 against a policy loss of ~2.0-2.5.
- **Validation log fields:** `world` (loss), `wm_acc1..K` (per-square accuracy at 1..K plies, all squares) and
  `wm_chg1..K` (accuracy on the squares whose piece differs from the current board: the informative number,
  since copying the current board already scores ~95% on all squares).

### Diffusion (arms D, DW): `line_mode="diffuse"`

- **Network:** the plain stack (`core` must be 0) with the same 15 line tokens as refine (5 PVs × 3 moves,
  padded to 80 tokens) and the same `struct` mask (squares and line tokens see each other; padding is seen by
  nobody). Parameter names are shared with refine (`ref_slot`, `ref_from`, `ref_to`, `ref_norm`, `ref_q`,
  `ref_k`, `ref_g`) plus `ref_mask`; the line readout is `refine_logits` (bilinear from/to over the squares,
  gated per token) on the residual after the last block.
- **Token input** (at the embedding layer): shown token = slot + from + to embeddings of its move; masked
  token = slot + mask embedding.
- **Training noise** (`diffusion_noise`): t ~ U(0, 1] per example, **stratified over the batch**
  (t_b = 1 - ((u + b/B) mod 1), one u per batch, a standard MDLM variance reduction), clamped at 1e-3. Each token
  that has a move is shown with probability 1 - t; tokens whose target is -1 are always masked and carry no loss.
- **Loss** (`diffusion_loss`): per example, Σ over masked tokens with a move of w_step · CE / t, divided by the
  example's Σ w_step over tokens with a move (so the expectation over masks is the weighted mean CE per token, on
  the same scale as refine's line loss); averaged over examples with at least one move. w_step = 1, 1/2, 1/4 for
  moves 1-3 of a line, as in `line_loss`. Multiplied by `--line-weight` (0.5, as refine).
- **Board losses:** policy (KD-mixed), WDL value, as usual, **on the same noisy pass** (as DESIGN.md says).
- **Inference** (`Pawn.denoise`, used by `forward` whenever a diffuse model is called without lines, so
  `Engine`, `mcts.py` and `puzzle_accuracy` work unchanged): T full passes; pass 1 has every token masked. After
  pass s < T, the n_masked(s) - n_masked(s+1) masked tokens with the highest top softmax probability are
  unmasked and show their argmax move from then on. Schedule (`Config.diff_schedule`, default **linear**):
  n_masked(s) = round(15 · (1 - s/T)) before pass s (0-based); i.e. the T passes run at noise levels 1, 1 - 1/T,
  ..., 1/T, the standard MDLM time grid, and the tokens still masked after the last pass are filled by its argmax
  but never fed back. "cosine" (MaskGIT, 15 · cos(πs/2T)) is available. **The move played is the policy head of
  the last pass.** T = 1 is exactly one pass with everything masked (checked bit-for-bit).
- **Main-line token:** `denoise` also returns `line0`, the main line's first-move logits from the pass that
  committed it (or the last pass); `Engine(use_line=True)` / `play.py --use-line` play it (masked to legal
  moves); validation reports its agreement with the best move (`line1_acc`), and `--eval-steps` scores puzzles
  with both.
- **Compute per move:** T passes of 13 layers over 80 tokens (plain: 64 tokens).
- **Validation for diffuse models** (`report=True`): runs `denoise` with T = `cfg.steps` (`--steps 2` in the
  pilot). `pol`, `acc`, `value` = policy/value after the last pass; `line`, `line_acc` = the first (fully
  masked) pass's line loss (t = 1, so plain weighted CE) and reply accuracy; `pol_T1`, `acc_T1` = the first
  pass's policy (= T 1); `line1_acc` = main-line first-move token vs the best move; world fields from the last
  pass.
- **Final puzzles:** `--eval-steps 1,2,4,8` adds `puzzles_steps[T] = {puzzles, puzzles_line, ...}` (policy head
  and main-line token at each T) to the final EVAL record and `solved_steps{T}`, `solved_steps{T}_line` (and the
  `_ema` versions) to `<name>.puzzles.npz`.

### Training-loop and log changes

- `losses(..., extra=None, steps=None)` still returns the same 6-tuple; the world loss and accuracy counts go
  into `extra` (required for world-model models; the loop adds `world_weight · extra["world"]`).
- The running training record `train` now has 7 entries (the 7th is the world loss, 0 without a world model);
  the step line prints `world` for world-model models.
- Defaults leave every existing run unchanged; new Config fields have defaults, so old JSON configs load as before.

### Design choices DESIGN.md left open (summary)

1. World-model weight 1.0; per-square mean CE; masked after a missing or illegal-looking move.
2. RW predicts the future boards after every core repeat; DW after the last block (one pass).
3. Diffusion t stratified over the batch, clamp 1e-3; loss normalised per example by its token count, with
   refine's 1, 1/2, 1/4 step weights.
4. Inference schedule linear (MDLM time grid), confidence = top softmax probability, argmax fed back,
   no legality filter on line tokens, no constraint that the 5 PVs differ.
5. Validation/default play T = 2 for D/DW (`--steps 2`); games pass `--steps T` explicitly.
6. Main-line token played only on request (`--use-line`); the primary move is the policy head.

## Commands for each arm (`infra/aws/batches/diff20_{a,b}_cmds.sh`; not launched)

Common: `C="--seed 0 --train data/lichess_l/train_00?.npz (000-009) --val data/lichess_l/val.npz --teacher-dir
data/lichess_t --positions 20000000 --ckpt-every 2000 --heads 8 --rel-bias --rel-graph keys --legal-mask
--pad-heads --wdl --layers 13 --dim 256 --kd-weight 0.8 --no-gab"`.

| Arm | Box | Command |
|---|---|---|
| R | a | `run d20_R $C --prelude 3 --core 6 --iters 3 --line-mode refine --line-len 3 --line-pvs 5 --eval-iters 2,3,6` |
| RW | a | R's flags `+ --world-plies 3 --world-weight 1.0` |
| D | b | `run d20_D $C --line-mode diffuse --line-len 3 --line-pvs 5 --steps 2 --eval-steps 1,2,4,8` |
| DW | b | D's flags `+ --world-plies 3 --world-weight 1.0` |

Games (protocol v2, as `v2_games_cmds.tmpl.sh`): `python -m pt.play <model>_ema --levels 1900 2200 2500 --book
pt/openings_v2.epd --avoid-repetition --steps T` for T in 1, 2, 4, 8 (and `--use-line` for the token variant if
wanted); R/RW with their default 3 repeats (`--iters` to change).

### Inference-only variant added: `commit_first=False`

The tiny-model tests below showed that once a PV's first move is committed, the policy head copies it (in
training a shown first move is always Stockfish's move, so the policy learns to trust it completely; at play time
it is the model's own guess). To be able to separate "imagined continuations help" from "copying an earlier
guess", `Pawn.denoise(commit_first=False)` (`Engine(commit_first=False)`, `play.py --no-commit-first`) never
unmasks the PVs' first moves: the schedule runs over the 10 reply/continuation tokens only, and the last pass's
policy decides with imagined continuations in view. This state (first moves masked, later moves shown) occurs in
training (tokens are masked independently), so it is in distribution. No training change; default is unchanged
(`commit_first=True`, as DESIGN.md describes). Optional for the games sweep.

## CPU test results (all run in this session)

### a. Future boards vs python-chess (`python -m tests.test_world data/lichess_l/val.npz 119991 [pvs]`)

Every encoded val position is rebuilt as a python-chess board in the model frame (root side = white, to move;
castling rights and ep file from `aux`), the line's moves are pushed (pawn to the last rank = queen), each
resulting position is re-encoded in the root frame (`encode_fen` with white to move) and compared on all 64
squares with `apply_moves`. It also checks that plies after a -1 are masked and that a move from an empty square
or the opponent moving our piece is flagged.

| Lines | Positions/lines | Plies compared | Square mismatches | Captures | Castling | En passant | Promotions | Under-promotion lines (skipped after the promotion) | Lines ending early (-1) |
|---|---|---|---|---|---|---|---|---|---|
| Main line (PV 1), all of val | 119,991 | 355,125 | **0** | 76,271 | 8,901 | 276 | 1,295 | 31 | 2,926 |
| All 5 PVs, all of val | 251,035 | 746,317 | **0** | 145,391 | 17,967 | 544 | 2,348 | 51 | 4,541 |

100% agreement on every legal ply. The under-promotion lines are lines whose continuation is only legal with the
under-promoted piece; `apply_moves` (and any from/to encoding) cannot represent them; they are skipped by the
test from that ply on and are 0.03% of main lines.

### b. Training, validation, save and reload (4 layers × 64, 8 heads, the BEST flags, `--no-gab`, WDL; 300 steps × 256 positions)

Data: the first 100,000 positions of `lichess_l/val.npz` as train, the last 19,991 as val (scratch copies, not
in the repo); no teacher (`--teacher-dir` absent, so KD is inactive); 500 puzzles. R: prelude 1 + core 2 × 3 +
coda 1. D: 4 plain layers. Validation every 100 steps (raw weights; the EMA at 300 steps is barely trained and is
not compared). A plain arm (P) was added as a reference.

| Arm | val pol @100 → 200 → 300 | val acc @300 | line loss (val) @100 → 300 | reply acc @300 | world (val) @100 → 300 | wm_chg 1/2/3 @300 | puzzles (500) |
|---|---|---|---|---|---|---|---|
| P (plain) | 2.474 → 2.341 → 2.220 | 0.340 | – | – | – | – | 28.6% |
| R | 2.430 → 2.242 → 2.123 | 0.361 | 3.895 → 3.089 | 0.171 | – | – | 36.2% (2/3/6 repeats: 37.2/36.2/35.8) |
| RW | 2.423 → 2.233 → 2.104 | 0.362 | 3.709 → 3.081 | 0.170 | 0.226 → 0.192 | 0.163 / 0.124 / 0.137 | 38.6% (37.6/38.6/38.0) |
| D (val at T = 2) | 3.464 → 3.240 → 3.141 | 0.303 | 4.278 → 3.326 | 0.153 | – | – | T=1/2/4/8: 24.2/22.4/20.8/20.2% (line token 23.2/22.8/23.2/22.8) |
| DW (val at T = 2) | 3.401 → 3.229 → 2.923 | 0.306 | 3.942 → 3.252 | 0.143 | 0.257 → 0.237 | 0.309 / 0.215 / 0.193 | T=1/2/4/8: 28.4/22.4/21.2/21.6% (line token 25.0 at all T) |

All losses fall over the 300 steps. World accuracy on all squares is ~0.97/0.94/0.92 (RW) and 0.96/0.93/0.91
(DW) at plies 1/2/3, mostly from copying; `wm_chg` (changed squares only) is the number to watch. Train-step
losses at step 200: R pol 2.502 / line 2.192; RW pol 2.494 / line 2.140 / world 0.372; D pol 2.014 / line 2.333;
DW pol 2.073 / line 2.263 / world 0.374; P pol 2.552.

Reload: each arm's saved `_ema` checkpoint, reloaded with `pt.model.load`, reproduces the EMA validation numbers
the run logged (max abs difference 0 for RW, D, DW; 6.6e-7 for R, whose run used 2 threads against 4 for the
check, i.e. float summation order), and a save → load round trip gives bit-identical outputs (policy, value,
WDL, line logits, world logits; for D/DW also the T = 4 play output). `tests/test_model_options.py` also runs
forward + backward for RW, D, DW and play at T = 1, 2, 4, 8 (and `commit_first=False`).

Policy at T = 1, 2, 4, 8 on the first 5,000 test-val positions (raw weights at 300 steps; plain P on the same
positions: pol 2.247, acc 0.334):

| Arm | T | policy CE | best-move acc | main-line token acc | with `commit_first=False`: CE / acc |
|---|---|---|---|---|---|
| D | 1 | 2.333 | 0.319 | 0.303 | – |
| D | 2 | 3.158 | 0.302 | 0.302 | 2.453 / 0.295 |
| D | 4 | 3.230 | 0.290 | 0.295 | 2.466 / 0.283 |
| D | 8 | 3.305 | 0.287 | 0.294 | 2.483 / 0.276 |
| DW | 1 | 2.320 | 0.318 | 0.305 | – |
| DW | 2 | 2.960 | 0.302 | 0.303 | 2.408 / 0.299 |
| DW | 4 | 3.051 | 0.290 | 0.298 | 2.446 / 0.287 |
| DW | 8 | 3.099 | 0.289 | 0.295 | (not run) |

At this size and training length, more denoising steps lower accuracy, and the policy CE jumps at T ≥ 2 because
the policy copies the committed main-line token with near certainty (policy argmax = main-line token argmax, over
all 4096 slots, in 74-78% of 200 random positions at T ≥ 2 vs 17% at T = 1). With 300 steps of a 234K-parameter model the imagined lines are
poor (reply accuracy ~15%), so this says nothing yet about the 9M model; it is recorded because it is the main
risk to decision rule 2 (see Risks).

### c. Play

- `Engine` on 200 non-terminal positions from random games (103 black to move, 19 with an en passant square), the
  300-step D checkpoint: **200/200 legal moves at T = 1, 2, 4, 8**, both with the policy head and with the
  main-line token (`use_line`). (The engine masks to legal moves, so this mainly checks that every path runs.)
  `forward(steps=1)` is bit-identical to one pass with every line token masked.
- `pt/play.py` against Stockfish 16 (installed in this sandbox with apt; the real protocol uses Stockfish 19 on
  the games box): 4 games at UCI_Elo 1320, 20 ms/move, each of D `--steps 1`, D `--steps 8`, DW `--steps 2
  --use-line`: all games completed (0-4, 0-4, 0.5-3.5 as expected from a 300-step toy model); the JSON records
  `steps`, `use_line`, `commit_first`.

### d. Old checkpoints unchanged

The original `pt/` and `pawn/` were copied before any edit. On 64 random `lichess_l` val positions, the old and
new code give **bit-identical** policy logits and values for `weights/n9_full_ema`, `weights/l1long_d14_ema`,
`weights/t4_ema` and `weights/keys180_final`, and identical `Engine` moves on 64 puzzle positions. The refine pilot
checkpoint is not in this checkout, so a refine model with the pilot's structure at small width (GAB, keys,
WDL, prelude 2 + core 2 × 3, 5 × 3 line tokens, random weights) was saved by the **old** code and loaded by both:
policy, value, WDL and the line logits at `iters=2` are bit-identical, and so are its engine moves.
`tests/test_model_options.py <orig> weights/n9_full_ema weights/l1long_d14_ema` (check 5) also passes. Re-run
after the last code change: all identical.

### e. Throughput (CPU, 13 × 256, training step = forward + backward + Muon/AdamW step)

**Reduced size:** batch 64, not 256, and a 20k-position slice of val, because the container's 15 GB is shared
and the kernel had already killed processes for memory. Positions/s at batch 64 on 4 cores (medians of 10 steps;
three runs, the first with 4 steps):

| Arm | run 1 | run 2 | run 3 | time per position vs plain |
|---|---|---|---|---|
| plain (B0 recipe) | 46 | 66 | 59 | 1.00× |
| R (3 + 6 × 3 + 4, refine) | 18 | 25 | 23 | 2.57 / 2.66 / 2.61× |
| RW | 20 | 27 | 24 | 2.32 / 2.45 / 2.50× |
| D (13 layers, 80 tokens) | 33 | 51 | 44 | 1.38 / 1.30 / 1.34× |
| DW | 37 | 51 | 46 | 1.23 / 1.29 / 1.28× |

The world model costs nothing measurable (RW and DW are within noise of R and D). Ratios: **R/RW ≈ 2.6×,
D/DW ≈ 1.3×** the plain step.

Play-time CPU wall-clock per position (random weights, 4 threads):

| | plain | R (3 passes) | D T=1 | D T=2 | D T=4 | D T=8 |
|---|---|---|---|---|---|---|
| batch 1 | 13.6 ms (1.00×) | 31.2 (2.30×) | 16.1 (1.18×) | 32.8 (2.41×) | 67.2 (4.95×) | 129.3 (9.51×) |
| batch 64 | 4.75 ms (1.00×) | 13.1 (2.75×) | 6.6 (1.39×) | 13.5 (2.83×) | 25.7 (5.40×) | 51.6 (10.85×) |

So in wall-clock D at T costs ~1.2-1.4 × T plain passes (80 tokens instead of 64), slightly more than the 13·T
layer-runs of DESIGN.md's compute rule; D at T = 2 costs about what R costs.

### Corrected cost estimate

On the L40S the 9M pilot measured `n9_nogab` 8,839 pos/s and the refine arm (with GAB) 2,980 (2.97× slower;
2.74× vs the GAB baseline at 8,174), consistent with the CPU ratio of 2.6×. Using the CPU ratios on the GPU
baseline (an assumption; GPU ratios can differ):

| Item | Estimate |
|---|---|
| R, RW: ~8,839 / 2.65 ≈ 3,300 pos/s → ~1.7 h each, + ~0.3 h evals/puzzles each | ~4 h box a ≈ $7 |
| D, DW: ~8,839 / 1.3 ≈ 6,800 pos/s → ~50 min each, + validation at T = 2 (~5%) and puzzles at T = 1, 2, 4, 8 × (policy, token) × (raw, EMA) | ~2.2 h box b ≈ $4 |
| Games: R, RW at 3 passes; D, DW at T = 1, 2, 4, 8 (8 settings), 900 games each. T = 8 costs ~11× a plain move on CPU, so the T = 4/8 settings take longer than DESIGN.md assumed | ~$3-5 |
| **Total** | **~$14-16** (DESIGN.md: ~$15) |

At $1.7/h (the ledger's L40S rate) the 6 h cap per box is not binding (box a ≈ 4 h). The estimate for D is
marginally above DESIGN.md's 1.2× (1.3× measured); R without GAB should be ~10% faster than the 9M refine arm.

## Risks and open points

1. **The policy copies committed tokens (affects decision rule 2).** Training shows the true first move of
   PV 1 in ~half of the examples (it is shown with probability 1 - t), and the policy head learns to play it.
   At play time, once the main line's first move is committed the policy plays that guess: the T ≥ 2 policy is
   essentially the main-line token committed at an earlier, less informed pass. In the toy model more steps
   lowered accuracy (0.319 → 0.287 from T = 1 to 8) and blew up the policy CE (overconfidence). A strong model
   may behave differently, but if more steps do not pay in the pilot, this mechanism is the first suspect.
   `--no-commit-first` (inference only, no retraining) is available to test it in the games sweep; a training
   fix (e.g. never showing PV first moves, or showing model-sampled rather than true tokens) would be a new arm.
2. **Validation `pol` for D/DW is at T = 2** and not comparable with R's or B0's; compare `acc`, `pol_T1` /
   `acc_T1` (T = 1, written by the code but added after the toy runs, so not in their logs) and the puzzles.
3. Line tokens are not constrained to legal moves or to distinct PVs at inference; slots whose PV does not
   exist in the data (1.5-4% of positions for PVs 2-5) are never trained and may commit junk moves.
4. Under-promotions in lines become queens in the world targets (0.03% of main lines).
5. GPU paths are untested here (no GPU): `torch.compile` of the diffuse forward (new `known` input, Python branch
   on `lines is None`) and bf16 autocast. `gpu_box.sh`'s `run` retries with `--no-compile` if training fails.
6. CPU throughput was measured at batch 64 (memory); GPU speeds in the cost table are extrapolated, not measured.
7. `play.py --mcts` builds `MCTSEngine` without `--steps`: a diffuse model searched with MCTS uses its own
   `cfg.steps` (2 for the pilot). MCTS is out of scope for this pilot (DESIGN.md rule 5).
8. The toy runs are 300 steps of a 234K-parameter model: they show that the code trains and lowers its losses,
   not which arm is better.
