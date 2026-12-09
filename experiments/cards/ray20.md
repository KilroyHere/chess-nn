# ray20: exact ray-visibility relations in attention, at 20M positions

- **Status:** running (with recur20, same boxes; launched 2026-12-09 20:35 UTC)
- **Card written:** before launch. Design and literature review: docs/ray_attention_plan.md. Replaces
  the 2M plan in [ray1](ray1.md): the user chose 20M positions so results are comparable with recur20.

## Question
The model is weak on hard tactics (about 30% at 2000-2400, 14% at 2400+). Does giving attention the
exact board relations help? The relations are: visible along a rank, file or diagonal; x-ray through
one own or opponent piece; knight; king; attacks; attacked-by. They are tried as a soft bias, as a
hard mask on some heads, as relation-aware keys, or as a replacement for GAB.

## Setup
Same as recur20: the first 20M Lichess positions with lines (`data/lichess_l` shards 000-009), best
config plus `--pad-heads`, seeds 0 and 1, batch 1024, checkpoints every 2,000 steps, 24 GB GPUs, one
run at a time. **Control: recur20's `base20_s0/s1`** (same data, code and boxes). Per-puzzle results
are saved for every run (`puzzles.npz`).

## Arms
| Arm | Flags | Params | Question |
|---|---|---|---|
| ray_bias | `--rel-graph bias` | 973,801 | Do exact relations help at all? |
| ray_mask_vis | `--rel-graph mask --rel-mask vis:2` (layers 1-4) | 973,161 | Hard masks, visible only |
| ray_mask_xray | `--rel-graph mask --rel-mask vis:2,xray:1` (layers 1-4) | 973,161 | Do forced x-ray heads help pins and skewers? |
| ray_keys | `--rel-graph keys` | 980,841 | Does gating each relation by the query beat a plain bias? |
| ray_nogab | `--rel-graph bias --no-gab --dim 104` | 933,361 | Can exact relations replace GAB? |

The control base20 has 973,161 parameters.

## Decision rule
- **Promote** an arm to a game test if it gains at least 0.7 points overall with both seeds positive,
  or at least 2 points in the 2000+ bands combined with no overall loss and the pin, skewer and
  discovered-attack themes moving the same way (McNemar per puzzle).
- **ray_nogab succeeds** if it holds within 0.3 points of base20 with 4% fewer parameters.
- Gains under 0.5 points, or seeds that disagree, are noise.
- Report pos/s for every arm from the same-GPU speed check: an arm that wins but costs more than 30%
  speed needs a faster implementation before it goes into a 180M run.
- **Game test:** 600 games per model vs Stockfish 19, as in recur20. Confirmed at +35 Elo with both
  seeds above base20's mean.

## Result
(pending)

## Decision
(pending)
