# raystack20: gated relation keys without GAB, at 20M positions

- **Status:** running (launched 2026-12-10)
- **Card written:** before launch. Follows [ray20](ray20.md), where both ray_keys and ray_nogab were
  confirmed in play (+42 and +43 Elo over base20).

## Question
ray_keys (relation scores gated by the query, GAB kept) had the best puzzle gain (+2.8) and ray_nogab
(plain relation bias replacing GAB) the best cost (−13% speed, 4% fewer parameters). Do they stack:
gated relation keys with GAB removed?

## Setup
Same as ray20: the first 20M Lichess positions (`data/lichess_l` shards 000-009), best config plus
`--pad-heads`, seeds 0 and 1, batch 1024, checkpoints every 2,000 steps, one run at a time on one
24+ GB GPU. Arm `ray_stack`: `--rel-graph keys --no-gab --dim 104`, 941,041 parameters.
Controls (already run, same data and flags): recur20's `base20`, ray20's `ray_nogab` and `ray_keys`.

## Decision rule
- **Over base20:** must pass the ray20 rule (at least 0.7 points with both seeds positive).
- **Replaces ray_nogab** as the preferred arm if it beats ray_nogab by at least 0.5 points with both
  seeds positive (against the same seed), and trains at least 0.7× base speed (same-GPU check).
- **Replaces ray_keys** only if it is within 0.3 points of ray_keys and faster.
- **Game test:** 600 games per seed vs Stockfish 19 at 1600/1900/2200, same CPU-box harness as ray20.
  Confirmed at +35 Elo over base20 with both seeds above base20's mean; reported against ray_nogab
  (2046) and ray_keys (2045) too.

## Result
(pending)

## Decision
(pending)
