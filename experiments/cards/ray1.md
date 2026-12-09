# ray1: exact ray-visibility relations in attention

- **Status:** superseded by [ray20](ray20.md): run at 20M positions alongside recur20 instead of at 2M
- **Card written:** before launch. Full design and literature review: docs/ray_attention_plan.md.

## Question
The model is weak on hard tactics (about 30% at 2000-2400, 14% at 2400+). Does giving attention the
exact board relations (visible along a ray, x-ray through one piece, knight, king, attacks) help, as a
soft bias, a hard mask on some heads, relation-aware keys, or as a replacement for GAB?

## Setup
Identical to phase 2 / lines: `train_000.npz`, 2M positions, best config + `--pad-heads`, seeds 0 and 1,
two runs at a time on one L4. Baseline: `lines.lines_base_s0/s1` (same data, config and code path;
re-run only if the code path changes). Per-puzzle results saved for every run (`puzzles.npz`).

## Arms
| Arm | Flags | Added params | Question |
|---|---|---|---|
| R1 | `--rel-graph bias` | about 0.6K | Do exact relations help at all? |
| R2 | `--rel-graph mask --rel-mask vis:2 --rel-mask-layers 4` | 0 | Hard masks, visible only |
| R3 | `--rel-graph mask --rel-mask vis:2,xray:1 --rel-mask-layers 4` | 0 | Do forced x-ray heads help pins and skewers? |
| R4 | `--rel-graph keys` | about 8K | Does gating each relation by the query piece beat a plain bias? |
| R5 | `--rel-graph bias --no-gab --dim 104` | -40K net | Can exact relations replace GAB? |

## Decision rule
- **Promote** an arm to a 20M-position confirmation if it gains at least 0.7 points overall with both
  seeds positive, or at least 2 points in the 2000+ bands combined with no overall loss and the pin,
  skewer and discovered-attack themes moving the same way (McNemar per puzzle).
- **R5 succeeds** if it holds within 0.3 points of baseline (frees 17% of the parameter budget).
- Report pos/s for every arm: a relation arm that wins but costs more than 30% speed needs a faster
  implementation before the confirmation run.

## Result
(pending)

## Decision
(pending)
