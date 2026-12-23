# RECIRC: training-free recirculation on the 9M model (design, written before any result)

Date: 2026-12-23. Method: Mozer et al., "Recirculation" (Google DeepMind, arXiv:2608.17981): run the stack
twice; on the second pass, add alpha × (the first pass's residual after layer s, rescaled per square to the
destination's norm) to the residual entering layer d < s. No weights change. Motivation: in 62% of the 9M
model's puzzle failures the right move was top at a middle layer and later dropped
(`experiments/interp/A3_mistakes.md`); recirculation hands the late layers' state back to the middle ones.

Tool: `tools/recirc.py`. Model: `weights/n9_full_ema`. Compute per move: 2 passes (26 layer-runs).

**Selection (dev only):** sweep s ∈ {7, 9, 11, 12, 13}, d ∈ {2, 3, 4, 5, 7} with d < s, alpha ∈ {0.05, 0.1,
0.2, 0.3} (88 settings) on 2,000 rows of the validation `dev` split and the `dev` half of the 10,000 puzzles
(first move). Rank by agreement gain + puzzle gain.

**Report (test only):** the top 3 settings, the one-pass baseline, and a control per setting (feedback taken
from a different position: same size of perturbation, wrong content) on the 10,000-row `test` split and the
`test` puzzles, split into visible vs consequence motifs.

**Rule for spending on games (~$1):** the best setting gains ≥ +1.0 point of agreement with Stockfish's best
move on `test` AND ≥ +1.0 point of puzzle first-move accuracy on `test`, AND beats its wrong-position control.
Otherwise the result is reported as is and nothing is spent. Comparison point for a games run: one pass 2459;
top-5 lookahead 2574 at about 6 passes.

**Amendment (same day, before the sweep finished).** Scoring 5,000 dev puzzles per setting made the sweep take
about 10 hours on this CPU. The sweep now scores dev agreement only; the 8 settings with the best dev
agreement then get dev puzzles, and the ranking by agreement + puzzles picks the top 3 among those. The test
procedure and the rule for games are unchanged. Seen before the change: 3 settings (s = 7, d = 2, alpha 0.05 to
0.2), all within ±0.25 points of baseline agreement on dev.
