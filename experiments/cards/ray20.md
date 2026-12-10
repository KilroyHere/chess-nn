# ray20: exact ray-visibility relations in attention, at 20M positions

- **Status:** done (2026-12-10). ray_keys and ray_nogab confirmed in play (+42 and +43 Elo).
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
Puzzles (10,000 Lichess puzzles, EMA weights), Lichess validation set, training speed from the same-GPU
speed check (L40S, base 38.1K pos/s), Elo vs Stockfish 19 (600 games per model, 1600/1900/2200).
Control: recur20's base20 (71.1 / 70.4, 2000+ bands 26.4, Elo 2013 / 1992, mean 2003).

| Arm | Puzzles s0 / s1 | Gain s0 / s1 | 2000+ bands (gain) | Val acc | Val pol | Train speed | Elo s0 / s1 (mean, vs base20) |
|---|---|---|---|---|---|---|---|
| **ray_keys** | 73.6 / 73.5 | +2.5 / +3.0 | 29.3 (+2.8) | 53.6 | 1.511 | 0.76× | 2032 / 2058 (2045, **+42**) |
| **ray_nogab** | 73.2 / 73.0 | +2.1 / +2.6 | 28.0 (+1.5) | 53.4 | 1.520 | 0.87× | 2015 / 2076 (2046, **+43**) |
| ray_bias | 72.6 / 72.3 | +1.5 / +1.8 | 28.3 (+1.8) | 53.4 | 1.519 | 0.80× | 2010 / 2034 (2022, +20) |
| ray_mask_vis | 71.4 / 71.7 | +0.3 / +1.3 | 27.7 (+1.3) | 52.9 | 1.535 | about 1.0× | not played |
| ray_mask_xray | 71.5 / 71.0 | +0.4 / +0.6 | 27.8 (+1.4) | 52.9 | 1.534 | 0.97× | not played |

- **Every relation arm helps on puzzles**, most in the hard bands (+1.3 to +2.8 at 2000+).
- **Soft relations beat hard masks.** The masks gain about 1.4 points in the 2000+ bands but little
  overall; ray_mask_xray misses the rule (+0.5 mean, 2000+ +1.4, rule 0.7 or 2.0). ray_mask_vis just
  passes on puzzles (+0.8 mean, both seeds positive) and was not played.
- **ray_keys** (relation scores gated by the query) is the best on puzzles: +2.8 mean, +2.8 in the
  2000+ bands, both seeds positive. Confirmed in play: +42 Elo, both seeds above base20's mean (rule
  +35).
- **ray_nogab replaces GAB with exact relations and comes out ahead:** +2.4 on puzzles, +43 Elo
  (both seeds above the base mean), with 4% fewer parameters (933K) and 13% slower training instead
  of 20-24%. Its success rule (within 0.3 of base) is passed by a wide margin.
- ray_bias passes on puzzles (+1.7) but is not confirmed in play (+20, under the +35 bar).
- Single-model Elo noise is about ±15-20, so +42/+43 are about 2 SD; the seeds of ray_nogab differ
  by 61 Elo, so its mean is the less certain of the two.

## Decision
- **Adopt exact ray relations.** Two arms are confirmed in play at about +42 Elo, both inside the
  30% speed limit.
- **Preferred: ray_nogab** for its cost (fewer parameters, 13% slower training, no GAB to maintain).
  ray_keys has the larger puzzle gain, especially at 2000+.
- **Next:** one 20M check that stacks them, `--rel-graph keys --no-gab --dim 104` (2 seeds, against
  base20 and ray_nogab), then a 180M run of the winner compared against `phase4.p4_full`.
- Drop the hard masks.
