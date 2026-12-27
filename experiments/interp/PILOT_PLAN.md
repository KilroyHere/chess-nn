# Plan for the LLM pilot: can an LLM explain this network from its internal measurements?

Status 2026-12-27: **done, see [PILOT_RESULTS.md](PILOT_RESULTS.md)**. Approved by the user (Opus 5.6 in both roles, $20 cap); cost $11.11. Replaces the Phase B proposal as the next step.

## Question

If an LLM is shown measurements from inside the 9M network, does the explanation it writes predict *new* cases, and how close does it get to the explanation we
found by hand? Phase A gives an answer key, so a fluent but wrong story can be caught.

## How it works

1. **Explainer.** For one target, an LLM sees 20 cases (position, highlighted square or move, measured number) and writes up to 150 words on what drives the number.
2. **Simulator.** A fresh call sees only an explanation and new positions, and predicts their numbers (0–100), 10 per call.
3. **Score.** Spearman correlation between predicted and measured numbers on 80 held-out cases per target.

| Explanation given to the simulator | What it tells us |
|---|---|
| none | floor: what chess sense alone gives |
| written by the LLM from the real numbers (2 per target, different cases) | the thing we test |
| written by the LLM from the same cases with numbers shuffled (2 per target) | control: does it make up a story that sounds right and still scores? |
| ours, from Phase A | ceiling (known targets only) |

Prompts call the target "a quantity inside a chess network". They do not name the component or hint at the answer. All arms get the same engine facts (win probability, reply or
line), so chess skill is not what is being tested. The explainer also says how sure it is that there is any pattern.

## Targets

**Five known**, passed by the free gate (`tools/pilot_items.py`, `pilot_gate.json`): our explanation, as a yes/no rule, must predict single cases.

| Target | Number to predict | Our explanation | Rule vs number, Spearman (95%) |
|---|---|---|---|
| K1 queen-danger head (A4) | attention to a square | own queen under attack | 0.78 (0.71–0.83) |
| K2 opponent-queen head (A1) | attention to a square | the opponent's queen; easy, a sanity check | 0.80 (0.74–0.84) |
| K3 last MLP (A13) | how far it lifts a sacrifice | lifts sound ones, lowers unsound ones | 0.82 (0.78–0.85) |
| K4 reply square (A14) | loss when one square is reset at layer 7 | large where the reply lands | 0.42 (0.28–0.54) |
| K6 follow-up square (A11) | loss when one square is blanked at layer 7 | large where our own next move lands | 0.59 (0.47–0.70) |

*Dropped by the gate:* K5, the late hand-over to the move's own square (0.22, 0.06–0.38). True on average, too noisy case by case.

**Five unknown:** sparse features of layer 8 (A8) that we cannot explain. Fixed choice: the five with the largest causal effect on the policy whose best simple label
has AUC below 0.9. There is no ceiling here, only the floor and the shuffled control.

## Rules, fixed now

Recovery = (LLM explanation − floor) / (ours − floor), averaged over known targets where ours beats the floor by at least 0.15. If fewer than three targets
qualify, the pilot is inconclusive.

- **Go on to a larger study** if recovery ≥ 50% and real beats shuffled (95% interval above 0, bootstrap over cases).
- **Stop** if recovery < 25% or real does not beat shuffled.
- **Between:** one revision of how the numbers are presented, only with a new go.
- **Unknown features**, reported separately: a useful sign if real beats shuffled in at least 3 of 5.

## Cost

Claude Opus 5.6 for both roles, through the Batch API at half price ($2 / $10 per million tokens in / out). List prices checked in the API reference dated 2026-12-10.

| Step | Calls | Assumed tokens per call (in / out) | Cost |
|---|---|---|---|
| Trial run at list price: 2 explainer + 6 simulator calls | 8 | as below | ~$0.60 |
| Explainer | 40 | 6,000 / 4,000 | $2.08 |
| Simulator | 440 | 3,000 / 2,500 | $13.64 |
| **Total** | 488 | | **~$16** |

- **The output length is a guess** (thinking is billed and cannot be turned off); the trial run measures it. **Cap: $20.** Batches go out in stages, and the next stage is not sent if measured use
  projects past the cap. If the trial shows it will not fit, we ask first or drop unknown features, and say so.
- Claude Sonnet 5.6 as the simulator would bring the total to about $9–10, at the risk that a weaker reader hides a good explanation.
- Everything else (items, scoring) runs free on this CPU.

## Before spending

1. The user says go, with the cap and the simulator model.
2. The API key goes in through the session's secure form, never in chat. The calls bill the user's own API account.
3. Prompts, item splits and scoring code are committed before the first call; the trial run uses cases that are not scored.

What is sent: chess positions, moves and measured numbers. No personal data, weights or source code. Opus 5.6 requires 30-day data retention on the API account.

## What this cannot show

- The LLM reads **measurements we chose**, not raw activations. A pass means "an LLM can turn good measurements into a correct, predictive explanation", not "it reads the network's mind".
- For known targets the highlighted squares come from our own hypotheses, which helps the explainer. The unknown features do not have that help.
- Explainer and simulator are the same model and may share blind spots. Ten targets give a direction, not a general rate.

## Details fixed before the first call (2026-12-27)

The user approved Opus 5.6 in both roles with a $20 cap. Code: `tools/pilot.py` (prompts, our explanations, splits, spend guard, scoring), `tools/pilot_features.py`.

- **Amendment:** an unknown feature must also be active on 0.5–20% of squares, or there is nothing to test. 1,502 of 2,048 were eligible; the five picked have a KL of 0.007–0.014 when removed
  (`pilot_features.json`). Each gets 60 active squares, 30 silent squares with the same kinds of piece, and 30 random silent ones.
- **Numbers** are rescaled to 0–100 between the target's 2nd and 98th percentile, the same way for every target.
- **Recovery** is the ratio of the mean gains over qualifying targets. The two LLM explanations per target are scored separately and averaged.
- **Missing answers** are asked for again in the next run of the same stage; cases still missing in any arm are left out of all arms.
- **Trial** uses spare K1 and K4 cases that are never scored.
- **How the calls are made (changed before any scored call, at the user's request):** through headless Claude Code instead of the API (`PILOT_BACKEND=claude-code`, results in `pilot_cc/`).
  Same model, effort, prompts, splits, rules and cap. Each call is isolated: no tools, no project files or instructions, empty folder. Differences: the JSON format is asked for in the prompt instead of enforced,
  Claude Code adds a short note about the machine and account (nothing about this project), and there is no batch discount. Cost is Claude Code's own list-price figure. Trial: 8 calls, $0.23, full run projected at $13.66.
