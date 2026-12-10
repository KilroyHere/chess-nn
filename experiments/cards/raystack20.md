# raystack20: gated relation keys without GAB, at 20M positions

- **Status:** done (2026-12-10). Ties ray_keys on puzzles with fewer parameters; not better in games.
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
Puzzles (EMA), Elo vs Stockfish 19 (600 games per model, same CPU-box harness as ray20), training speed
from the runs themselves (all on L40S; base20's runs 33.1K pos/s):

| Arm | Params | Puzzles s0 / s1 | Gain vs base20 | vs ray_nogab | vs ray_keys | 2000+ bands | Val acc / pol | Train speed | Elo s0 / s1 (mean) |
|---|---|---|---|---|---|---|---|---|---|
| base20 | 973K | 71.1 / 70.4 | | | | 26.4 | 52.8 / 1.538 | 1× | 2013 / 1992 (2003) |
| ray_nogab | 933K | 73.2 / 73.0 | +2.1 / +2.6 | | | 28.0 | 53.4 / 1.520 | 0.91× | 2015 / 2076 (2046) |
| ray_keys | 981K | 73.6 / 73.5 | +2.5 / +3.0 | | | 29.3 | 53.6 / 1.511 | 0.79× | 2032 / 2058 (2045) |
| **ray_stack** | 941K | 73.4 / 73.4 | +2.3 / +3.0 | +0.2 / +0.4 | −0.2 / −0.1 | **29.6** | 53.5 / 1.513 | 0.85× | 2018 / 2047 (2033, +30) |

- **Puzzles:** passes over base20 (+2.6 mean, both seeds positive). It sits between its parents: ahead
  of ray_nogab by 0.3 (rule to replace it: 0.5) and level with ray_keys (−0.15, rule: within 0.3 and
  faster: met, 0.85× vs 0.79×, with 4% fewer parameters). Best of any 20M model in the 2000+ bands.
- **Games:** +30 Elo over base20 with both seeds above its mean, just under the +35 bar, and about 13
  Elo behind both parents. Within noise of them (about ±17 for a difference of two arm means), so the
  games show no gain from stacking.

## Decision
- **Not adopted over ray_nogab**, which stays the preferred 20M arm: the stack's puzzle edge (+0.3) is
  under the bar and it is not better in games, and ray_nogab trains faster (0.91× vs 0.85×).
- ray_stack is an acceptable cheaper substitute for ray_keys (same puzzles, fewer parameters,
  slightly faster), but nothing here argues for it over ray_nogab.
- The 180M question is answered by [ray180](ray180.md) (ray_keys at full data).
