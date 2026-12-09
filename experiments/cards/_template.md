# <batch>: <one-line title>

- **Status:** planned | running | done | abandoned
- **Dates:** launched YYYY-MM-DD, finished YYYY-MM-DD
- **Cost:** GPU-hours from the registry; dollars estimated from spot price
- **Card written:** before launch | after launch, before results | retroactively

## Question
What we want to learn, and why it might work. Link the backlog item or plan.

## Setup
Data (shards, positions), fixed config, seeds, hardware, how many runs at once, the baseline.

## Arms
| Arm | Flags | Added params | Question |
|---|---|---|---|

## Decision rule
Written before launch. What result promotes an arm, what result kills it, and what counts as noise.

## Result
Numbers from `python tools/track.py table <batch>` and any match/eval rows. Name run ids.

## Decision
What we did because of it (adopted, dropped, promoted to a bigger test) and the follow-ups.
