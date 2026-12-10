# recur20: more computation per move (recurrent depth, line refinement) and heads2 at 20M

- **Status:** done (2026-12-10). heads2 does not hold at 20M; recurrent depth does not help; line
  refinement is confirmed in play (+57 Elo) but trains 4× slower.
- **Card written:** before launch. Design, prior work and requirements: docs/recurrence_plan.md.

## Question
1. Does the best-line gain (heads2: +3.4 puzzle points, +83 Elo at 2M) hold at 10× the data?
2. Does more computation per move help a 1M-parameter model: a shared core run twice (R1), a core run
   a variable number of times with more iterations at play time (R2), or several lines refined
   together and read by the move choice (R3)?

## Setup
First 20M positions of the Lichess evals with lines (`data/lichess_l` shards 000-009, same positions
as Phase 2's 20M runs), best config + `--pad-heads`, seeds 0 and 1, batch 1024, the standard schedule
for 20M. 24 GB GPUs, one run at a time (the training set sits on the GPU), checkpoints every 2,000
steps. Four boxes share recur20 and ray20: per seed, one box runs base20, heads2_20, rec2, recvar and
ray_nogab, the other the four ray arms and refine. The account's spot GPU quota fits two boxes, so
the seed-0 boxes run first and the seed-1 boxes start when they finish. Per-puzzle results saved.
Phase 2's `p2_best20` (71.2%, older code path) is a sanity check for base20, not the control.

## Arms
R1, R2 and R3 are named rec2, recvar and refine in the run names. All three have 2 prelude layers, a
4-layer shared core and 2 coda layers (8 layers' worth of weights, as base20).

| Arm | Flags | Params | Compute vs base | Question |
|---|---|---|---|---|
| base20 | best config | 973,161 | 1× | Control |
| heads2_20 | `--line-mode heads --line-len 2` | 985,577 (973K at play) | 1.05× | Does heads2 hold at 20M? |
| rec2 (R1) | `--prelude 2 --core 4 --iters 2` | 973,257 | 1.5× | Does extra computation help? |
| recvar (R2) | `--prelude 2 --core 4 --iters 4 --iters-train 1-4 --bptt 2`; tested at 1, 2, 4, 8 | 973,257 | about 1.75× in training | Does thinking longer at play time help? |
| refine (R3) | `--prelude 2 --core 4 --iters 3 --line-mode refine --line-len 3 --line-pvs 5`; tested at 2, 3, 6 | 996,393 | about 2.8× | Does refining lines, then deciding, beat heads2? |

## Decision rule
- **heads2_20:** adopt for the 180M run if it gains at least 0.7 points over base20 with both seeds
  positive (as at 2M), then confirm in games.
- **R1, R2 vs base20; R3 vs heads2_20** (R3 sees the same line targets, so heads2 is its fair
  control): promote to a game test if it gains at least 1.0 point with both seeds positive, or at
  least 2 points in the 1600+ bands with no overall loss.
- **R2's test-time scaling** counts as real if the 2000+ bands improve by at least 1 point from 2 to 8
  iterations in both seeds. A flat or falling curve means the model doesn't use the extra
  iterations.
- **Cost limits:** up to 4× play-time compute is acceptable (the browser engine stays fast at 1M
  parameters); a training slowdown is acceptable for this test, but a promoted arm's cost goes into
  the 180M decision.
- Gains under 0.5 points, or seeds that disagree, are noise.
- **Game test:** 600 games per model vs Stockfish 19 (1320, 1600, 1900, or 1600, 1900, 2200 if these
  models are near 2000). Confirmed at +35 Elo with both seeds above the control's mean.

## Result
Puzzles (10,000 Lichess puzzles, EMA weights), Lichess validation set, training speed from the same-GPU
speed check (L40S, base 38.1K pos/s), Elo vs Stockfish 19 (600 games per model, 1600/1900/2200):

| Arm | Puzzles s0 / s1 | Gain vs base20 s0 / s1 | 2000+ bands | Val acc | Val pol | Train speed | Elo s0 / s1 (mean) |
|---|---|---|---|---|---|---|---|
| base20 | 71.1 / 70.4 | | 26.4 | 52.8 | 1.538 | 1× | 2013 / 1992 (2003) |
| heads2_20 | 71.2 / 71.0 | +0.1 / +0.5 | 26.0 | 52.9 | 1.539 | 0.96× | not played |
| rec2 | 70.9 / 71.3 | −0.1 / +0.8 | 26.4 | 53.2 | 1.526 | 0.69× | not played |
| recvar (4 repeats) | 68.5 / 68.4 | −2.6 / −2.0 | 25.0 | 51.8 | 1.567 | about 0.63× | not played |
| **refine** (3 repeats) | 72.2 / 72.3 | +1.1 / +1.9 (vs heads2_20 +1.0 / +1.4) | 27.9 | 53.8 | 1.507 | 0.23× | 2039 / 2080 (**2060, +57**) |

recvar at each test-time repeat count (puzzles; 2000+ bands), s0 / s1:

| Repeats | 1 | 2 | 4 (trained max) | 8 |
|---|---|---|---|---|
| s0 | 68.1; 23.2 | 69.1; 25.0 | 68.5; 25.7 | 66.6; 23.6 |
| s1 | 67.9; 22.9 | 68.7; 23.3 | 68.4; 24.3 | 66.5; 22.6 |

refine at 2 / 3 (trained) / 6 repeats: s0 70.4 / 72.2 / 70.1, s1 70.3 / 72.3 / 71.8.

- base20 reproduces Phase 2's `p2_best20` (71.2%): the new code path and the rebuilt data agree.
- **heads2 does not hold at 20M:** +0.3 mean (rule 0.7) against +3.4 at 2M. The line targets helped a
  data-starved model and add little once it sees 10× the positions.
- **Recurrent depth does not help.** rec2 is noise (seeds disagree). recvar is 2.3 points worse and
  its curve falls past the trained repeat count in both seeds: the model does not learn to use extra
  repeats (rule: +1 point in the 2000+ bands from 2 to 8; observed −1.4 and −0.7).
- **refine passes** (+1.0 and +1.4 over heads2_20, rule 1.0) and is confirmed in play: +57 Elo over
  base20, both seeds above base20's mean (rule +35). Its fair control heads2_20 did not play, but
  heads2_20 is level with base20 on puzzles (+0.3) and validation, so it is unlikely to explain +57.
- Costs: refine plays at about 2.5× base compute (16 layer passes instead of 8, 80 tokens instead of
  64), inside the 4× limit, but trains at 23% of base speed. recvar's first attempt crashed on the GPU
  (autocast weight cache left the core without gradients, fixed in ba95095) and was rerun.

## Decision
- **Drop heads2** from the next long run: it no longer earns its place at 20M.
- **Drop rec2 and recvar.** Plain recurrent depth gives this 1M model nothing, and the variable-depth
  version does not learn to think longer.
- **refine is the only recurrence result worth keeping**, but at 4.3× the training cost it is not
  the next thing to scale. The ray arms (ray20 card) gain as much Elo for 13-24% cost. If refine is
  revisited, stack it on the chosen ray arm and make it cheaper first (fewer line tokens, 2 repeats).
