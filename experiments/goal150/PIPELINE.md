# Reproducing the goal150 model

Every step below is a script in this repository; each AWS box runs one batch file from
`infra/aws/batches/` on a commit packaged by `infra/aws/mkphase.py` (`git archive HEAD`, so the run
record names the exact code). Commands are run from the repository root with AWS credentials exported.

## 1. Data (already in S3, from earlier phases)

- `data/lichess/train_000-125.npz`: 254,517,883 Lichess cloud-eval positions (Stockfish MultiPV),
  `prep.py` format: `boards`, `aux`, `moves` (legal-move slots, 65535 = empty), `probs` (soft policy
  target from the PVs), `q`, `value`. Validation: `data/lichess/val.npz` (119,991) and
  `data/cb/test_test.npz` (ChessBench test, 62,558).
- `data/lichess_l/train_000-009.npz` + `val.npz`: the 20M pilot subset.
- Puzzles: DeepMind's `puzzles.csv` (10,000 rated puzzles), fetched on each box.

## 2. Teacher (T4)

```bash
bash tools/launch_teacher.sh
```

Runs `infra/aws/batches/teacher_cmds.sh` on one g6e.xlarge (L40S): `pt.train` with keys relations +
GAB, 10 layers × 192, 8 heads (3,989,561 params), Muon 0.02 + AdamW 0.003, WSD (warmup 500, last 25%
decayed), EMA 0.998, 254M positions (~5.2 h at 13.6K pos/s). Then `pt/teacher_label.py` writes T4's
softmax over each shard's legal-move slots (float16) to `data/lichess_t/train_XXX.npz`, uploaded
through presigned PUTs (~1.5 min per 2M-position shard).

## 3. Student

```bash
bash tools/launch_student.sh l1_d14 0.8 762000000 --rel-graph keys --no-gab --layers 14 --dim 80
```

Fills `infra/aws/batches/student_cmds.tmpl.sh`: deep14 (keys relations, no GAB, 14 layers × 80,
8 heads with padded heads, rel-bias, legal mask; 981,889 params), all 126 shards, policy target
`0.2 × Stockfish target + 0.8 × T4 softmax` (`--teacher-dir data/lichess_t --kd-weight 0.8`), same
optimiser/schedule as the teacher, 762M positions (3 passes). The box waits until every label file is
present before training. Spot interruptions: relaunch the same user data
(`infra/aws/out/userdata_student_<name>.sh` via `infra/aws/launch2.sh`); the box restores
`results.tgz` and `pt.train` resumes from its last checkpoint (every 2,000 steps).

Pilot settings (20M positions) are in `infra/aws/batches/pilot20*_cmds.sh`; online distillation uses
`--teacher <weights> --kd-weight w` instead of precomputed labels.

## 4. Evaluation (protocol v2)

```bash
bash tools/v2_games.sh <batch> <experiment> <model> [model ...]   # models under data/models/ in S3
bash tools/box_results.sh <batch> 'v2_*'                           # fetch and summarise
```

Runs `pt/play.py --book pt/openings_v2.epd --levels 1900 2200 2500 --avoid-repetition` (default
`--movetime 0.05` s)
on a 32-vCPU CPU box: each of 150 book openings with both colours against Stockfish 19
`UCI_LimitStrength` (1 thread, 16 MB hash, 50 ms/move), 900 games per model. Elo is the maximum-
likelihood rating on the UCI_Elo scale with a 95% likelihood-profile interval. Locally:

```bash
python -m pt.play data/models/<model> --book pt/openings_v2.epd --levels 1900 2200 2500 \
  --avoid-repetition --stockfish /path/to/stockfish --json out.json
```

`tools/diagnose.py` replays games with Stockfish depth-14 review (mistake rates by phase, thrown wins).

### One-ply value lookahead (reported separately)

`--lookahead k --la-weight a` makes `pt.engine.Engine` take the top k moves by policy, run the value head
on each resulting position in one batch (mate 1.0; stalemate, dead draw and claimable repetition 0.5)
and play `argmax(log policy + a · logit(1 − child value))`. The setting used is k = 5, a = 2 (6 forward
passes per move); `--lookahead 999` scores every legal move. Same protocol otherwise:

```bash
python -m pt.play data/models/<model> --book pt/openings_v2.epd --levels 1900 2200 2500 \
  --avoid-repetition --lookahead 5 --la-weight 2 --stockfish /path/to/stockfish --json out.json
```

### Final-candidate batch and the DeepMind 9M comparison

```bash
TMPL=final_eval_cmds.tmpl.sh bash tools/v2_games.sh <batch> <experiment> <model>
```

Runs `infra/aws/batches/final_eval_cmds.tmpl.sh`: v2 one-pass, v2 with top-5 lookahead, then two
300-game matches (`pt/match.py`, the 150 v2 openings × both colours) against DeepMind's released 9M
action-value model, one with each of our settings. `pt/dm9m.py` wraps that model (searchless_chess
code + the 9M Orbax checkpoint; `DM_SRC`, `DM_CKPT`) as a batched engine: one forward pass per legal
move, argmax expected win probability. A match engine is a checkpoint path, `path@la5`, or `dm9m`:

```bash
python -m pt.match data/models/<model>@la5 dm9m --book pt/openings_v2.epd --json m.json --pgn m.pgn
```

`infra/aws/batches/dm9m_cmds.sh` installs the JAX side on a box and plays the 9M model under v2.

## 5. Cost tracking

`infra/aws/cost.py add <instance> <experiment> <note>` on launch (the launch scripts do this);
`cost.py update` closes finished boxes; `cost.py report` prints spend per box and experiment from the
recorded spot prices and runtime (records in `experiments/budget/instances.jsonl`).
