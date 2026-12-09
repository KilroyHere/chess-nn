# How experiments are tracked

Everything needed to reproduce or compare a run lives in this repo or in the run's S3 folder.

| What | Where | Written by |
|---|---|---|
| Code and launch scripts | this repo (`pt/`, `prep.py`, `infra/aws/`) | you, committed before launch |
| One line per training run | `experiments/registry.jsonl` | `pt/train.py` on the box, ingested by `tools/track.py` |
| Elo matches | `experiments/matches.jsonl` | `tools/track.py matches` |
| Other evaluations (cross-eval etc.) | `experiments/evals.jsonl` | `tools/track.py evals` |
| Why a batch ran and what we decided | `experiments/cards/<batch>.md` | you: before launch, then after results |
| Weights, logs, per-puzzle results | `s3://…/pawn-experiments/runs/<run_id>/` | `tools/track.py ingest` |
| Browsable view | `experiments/dashboard.html` | `tools/track.py dashboard` |

## Names

- **batch**: one launch of one GPU box with one command file, e.g. `lines`, `ray1`, `phase6r2`.
- **run name**: `<arm>_s<seed>`, e.g. `lines_ar2_s1`. Arms without seeds just use the arm name.
- **run_id**: `<batch>.<name>`, unique forever, e.g. `lines.lines_ar2_s1`.
- **parent**: for fine-tunes, `<run_id>@ema` or `<run_id>@raw`, set with `--parent` next to `--init`.

## The loop

1. **Card first.** Copy `experiments/cards/_template.md` to `experiments/cards/<batch>.md`. Fill in the
   question, setup, arms and the decision rule *before* launching, so the rule can't bend to the result.
2. **Commit.** `infra/aws/mkphase.py` ships `git archive HEAD` and refuses a dirty training tree, so
   every run records the exact commit it ran (`PAWN_COMMIT`) plus a hash of the code (`code_hash`).
3. **Launch.** Put the commands in `infra/aws/batches/<batch>_cmds.sh`, then:
   `python infra/aws/mkphase.py <batch> infra/aws/batches/<batch>_cmds.sh <hours> <data files...>` and
   `bash infra/aws/launch2.sh <batch> infra/aws/out/userdata_<batch>.sh`.
   Each finished run writes `<name>.run.json` (registry record: config, commit, data fingerprints,
   instance type, final metrics for raw and EMA weights, learning curve) and `<name>.puzzles.npz`
   (solved flag per puzzle id, for theme breakdowns and paired tests without re-running).
4. **Ingest.** When the box is done, pull `results.tgz`, extract it, then:
   `python tools/track.py ingest <batch> <dir>` (registry + upload to `runs/<run_id>/`),
   `python tools/track.py matches <batch> <dir>` if matches were played.
5. **Read.** `python tools/track.py table <batch>` prints arms as mean ± SD over seeds.
   `python tools/track.py dashboard` rebuilds the HTML view.
6. **Decide.** Fill in the card's Result and Decision, apply the rule as written, commit
   registry + card + dashboard together. `python tools/track.py check` must pass (every batch has a
   card, every parent and match points at a known run).

## Rules of thumb

- Never edit a registry line by hand except `notes`; re-ingest instead (notes survive re-ingest).
- Compare arms only within a batch, or against a baseline with the same data digest and code path.
  `data.digest` and `code.code_hash` in the registry make that checkable.
- 2M-position runs on 2 seeds resolve about 0.5 puzzle points; anything smaller is noise.
  Elo from 600 games has a standard error of about ± 15–20.
- A run that dies is still a row (`status: partial`). Don't delete it; say why in `notes`.

## History

Runs from Phases 1–6 (before this system) were backfilled by `experiments/backfill_2026_12.py`
from the results each box uploaded. They have no git commit, but `code.code_hash` is computed from
the batch's own `code.tgz` (kept in S3 at `code.code_tgz`), and data fingerprints come from the
shards in S3. Their cards were written afterwards and say so.
