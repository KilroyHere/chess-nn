# Phase A report: how the 9M network plays

**Paper-style write-up of the main result: [paper/PAPER.md](paper/PAPER.md).** This report keeps the full list of findings.

Subject: `weights/n9_full_ema` (8.66M parameters, 13 layers × 8 heads, width 256; told board relations and
a learned per-offset position table in every attention layer). The 1M model `weights/l1long_d14_ema` serves
as a comparison. Starting point: `REPORT.md` (first study). Each step has its own write-up with numbers,
controls and caveats:

| Step | Write-up | Main tools |
|---|---|---|
| A1 head atlas (all 104 heads) | [A1_head_atlas.md](A1_head_atlas.md), [atlas_n9.md](atlas_n9.md) | `tools/head_atlas.py` |
| A2 the layer-1 core | [A2_layer1_core.md](A2_layer1_core.md) | `tools/l1_core.py` |
| A3 mistakes and overthinking | [A3_mistakes.md](A3_mistakes.md) | `tools/mistakes*.py` |
| A4 the queen head | [A4_queen_head.md](A4_queen_head.md) | `tools/queen_head.py` |
| A5 causal tracing on minimal pairs | [A5_causal_tracing.md](A5_causal_tracing.md) | `tools/causal_trace.py` |
| A6 1M vs 9M | [A6_1m_vs_9m.md](A6_1m_vs_9m.md) | `tools/compare_models.py` |
| A7 policy and value heads | [A7_policy_value_heads.md](A7_policy_value_heads.md) | `tools/policy_value.py` |
| A8 sparse features | [A8_sparse_features.md](A8_sparse_features.md) | `tools/sae.py` |
| A9 the MLPs, layer by layer | [A9_mlp_ablations.md](A9_mlp_ablations.md) | `tools/mlp_ablation.py` |
| A10 what drops a found move | [A10_dropped_moves.md](A10_dropped_moves.md) | `tools/dropped_move.py`, `tools/dropped_followup.py` |
| LLM pilot | [PILOT_RESULTS.md](PILOT_RESULTS.md) | `tools/pilot.py`, `tools/move_features.py` |
| A19 the reply test on Pawn | [A19_pawn.md](A19_pawn.md) | `tools/pawn_reply.py` |
| A18 quiet replies | [A18_quiet_replies.md](A18_quiet_replies.md) | `tools/quiet_data.py`, `tools/quiet_test.py` |
| A17 the per-move step | [A17_per_move.md](A17_per_move.md) | `tools/per_move.py`, `tools/per_move_heads.py` |
| A16 the reply circuit | [A16_reply_circuit.md](A16_reply_circuit.md) | `tools/reply_circuit.py` |
| A15 look-ahead or pattern | [A15_lookahead_or_pattern.md](A15_lookahead_or_pattern.md) | `tools/twin_test.py`, `tools/deeper_test.py`, `tools/deeper_split.py` |
| A14 the opponent's reply | [A14_reply_test.md](A14_reply_test.md) | `tools/reply_test.py`, `tools/reply_strict.py` |
| A13 the last MLP and sacrifices | [A13_safety_bias.md](A13_safety_bias.md) | `tools/safety_pairs.py`, `tools/safety_units.py` |
| A12 checks before going further | [A12_decision_checks.md](A12_decision_checks.md) | `tools/decision_checks.py`, `tools/mistake_signal.py` |
| A11 look-ahead | [A11_lookahead.md](A11_lookahead.md) | `tools/lookahead_probe.py`, `tools/lookahead_followup.py` |

Everything ran on the session's CPU (4 cores); no GPU and no paid API was used. Shared infrastructure for
Phase B: `tools/hooked.py` (one hookable forward pass for both models, checked against `pt/model.py` to
3e-5; fixed `dev`/`test`/`reserve` splits of the validation file; a fixed puzzle split).

## What is understood

**1. How the board gets in.** The input embedding is tiny (norm ~45). Layer 1 re-embeds the board at the
scale the rest of the network works at (~70,000).
- Two heads do most of it: L1.7 (attends to its own square) and L1.6.
- Both can be replaced by a fixed (square, piece) lookup table at a cost of 0.5 points of agreement with
  Stockfish (A2). Mean-ablating either loses 19–36 points.
- So the "most important heads" are infrastructure, not reasoning.
- The 1M model does the same with five heads (A6).

**2. The network is told the geometry, and mostly reads it.**
- Removing the relation input drops agreement from 56.5% to 16.9% (REPORT, A6).
- Two thirds of all heads have attention patterns closer to what the given relations and position table
  produce alone than to what content produces; 55 of 104 heads mainly read one relation (A1).
- Clean relations alone do not settle a decision, though: on minimal pairs they restore 5% (A5). The
  network processes them over the first few layers.

**3. A few learned specialists, one understood end to end.** Six heads track a particular piece by
content (A1). The last-layer queen head is a **queen-in-danger** head (A4):
- It attends to the own queen 50% of the time when the queen is attacked, against 10% when it is safe.
- The "attacked" signal sits in the queen's own key: swapping keys between positions moves the attention.
- It raises queen moves.
- The 1M model has the same head with the same behaviour (A6).

**4. Where a decision lives.** On 400 minimal pairs (one piece removed flips the move; Stockfish agrees in
90%):
- The information starts on the edited square and leaves it within a few layers.
- It passes through other squares mid-network and collects on the **to-square of the chosen move** (61% of
  the effect by the last layer).
- The from-square carries almost none (A5).
- Consistent with this, the policy's legal-move logits are 97% additive in (from, to) (A7).

**5. How it makes mistakes.**
- Mistakes are rare on ordinary positions: 2.8% of moves lose ≥10 points of win probability.
- On puzzles it fails 17% of first moves whose point is a consequence, against 1% where the motif is
  visible on the board now (A3).
- **Found then discarded.** In 62% of puzzle failures the tuned lens shows the right move as top choice at
  some middle layer, about twice the rate for an ordinary runner-up in correct positions (70% vs 37% at
  final rank 2).
- **The reply is found more easily one move later** (but it is used when choosing, only with less weight: A14)**.** After its own mistake, the network as the opponent finds the
  refutation 78% of the time. Its value head, before that reply, underrates the opponent by 9 points.
- Search fixes this: MCTS-128 raises puzzle first moves from 89.8% to 99.0% right (A3).

**6. Heads of the network.**
- The policy knows nothing about legality: 0.8% of its unmasked mass is on legal moves.
- Every last-layer head sharpens the chosen move.
- The value head matches Stockfish (r 0.973, calibrated), and its piece values are pawn 1 : knight 3.6 :
  bishop 3.9 : rook 4.5 : queen 6.8 in the middlegame (A7).

**7. Sparse dictionaries are faithful, but simple labels don't explain them.**
- TopK dictionaries at layers 4, 8 and 12 splice back into the network at KL ≤ 0.034, against 0.17–0.38
  for a PCA of the same size.
- Only ~2% of their features match one of 21 simple chess labels.
- A dictionary on a *randomly initialised* network matches simple labels just as well, since board facts
  are input.
- The trained network has better single features only for tactical facts: hanging pieces, pins, and the
  square Stockfish moves to (A8). That is the case for Phase B's LLM labelling with a random-feature control.

**8. The 1M and 9M are the same kind of network.** They share the layer-1 lookup, reliance on told
relations, the queen trackers and the threat map. Residual-stream CKA is 0.8 for matched layers, and they
play the same move 86% of the time. The 9M settles its move earlier: half of final moves are on top by 46%
of the depth, against 75% for the 1M (A6).

## Added after the first report (A9–A11)

**9. The MLPs.** Layer 1's MLP is part of the re-embedding (a lookup replaces it); layers 2–12 each matter a
little and compute from context; the **last MLP makes the final call**: its output is over half the final
residual, and removing it costs 6 points of agreement (A9). The 1M model has the same structure.

**10. Why found moves are dropped.** 45% are lost in the last two layers, the rest earlier. The last MLP is the
largest single cause for the late ones (A12), chosen on half the puzzles and verified on the other half:
- Removing it alone makes the network play the dropped solution in 39% of held-out cases, against 14% for
  never-found solutions and 16–24% for random components, while keeping 96.5% of solved puzzles.
- It overrides sacrifice-like moves most: 49% of failures fixed when the solution leaves the piece en prise,
  32% otherwise.

*Superseded 2026-12-27 by [A13](A13_safety_bias.md): on ordinary positions this MLP raises sound sacrifices and lowers unsound ones.
The "safety prior" reading came from looking at failures and puzzles.*

It behaves like a learned safety prior, the pattern Sandmann et al. found in Leela, here located in one
component (A10).

**11. Look-ahead exists, for the network's own follow-up.**
- **Readable.** When choosing its first move, the network represents the square its second move will land
  on: 40% top-1 among 64 squares even when that square is empty now, where the board and a random network
  give 0%.
- **Used.** Erasing the information there in layers 4–8 lowers the first move's probability (log-prob
  −0.4 to −0.5, control ~0).
- **The reply is read, not used.** *Overturned 2026-12-27 by [A14](A14_reply_test.md): when the reply decides whether the move is good, the network does use it.* The opponent's reply square is readable (51%) but erasing it does not
  hurt the choice.

The 1M has the same mechanism. A14 corrects the conclusion first drawn here: the network does weigh the opponent's best answer when choosing.

**12. The reply is weighed per move** ([A15](A15_lookahead_or_pattern.md)). Compare two moves by the same piece where the reply punishes only one. Switching
the reply off lifts that one and not the other: +1.87 logits (1.41–2.34) over 123 cases. On 147 fresh cases where nothing obvious about the
squares separates the two moves: +1.15 (0.80–1.52), with the 1M at +0.94. The signal is real but weak: the 9M still prefers the refuted move in 40% of those cases.

**13. The reply circuit, head by head** ([A16](A16_reply_circuit.md)). On the square where the reply lands, early heads look back along the told attack relation at the
attacker, and MLPs turn that into a danger mark. Seven later heads read the mark from our move's square, and the last MLP gives the verdict. On held-out cases 12 of 63 parts write 94% of the signal, and holding the
7 heads removes 82% of the effect (37% on fresh cases). For quiet replies only the writing half applies (item 15).
The 1M has the same circuit in other heads: 97% written by 12 parts, 90% removed by holding its movers (52% on fresh cases).

**The per-move step** ([A17](A17_per_move.md)). Two moves by the same piece get different messages about the same danger: heads tuned to different geometry (a knight's move away, along a line, from anywhere) look
at it with different strength from each landing square. With the other move's message, the punished move loses 0.15 instead of 0.68. The MLPs at the landing square turn the message into the verdict (holding them removes 90%).
Which heads matter is spread out and varies by case. Both models agree on this.

**14. The most influential layer-8 features are maps of candidate moves** ([pilot](PILOT_RESULTS.md)). An LLM shown only measurements said of five unexplained features that they mark squares a given piece kind can move to
(our bishop, our knight, their knight, our pawn, a strong move of theirs). On new boards four of five hold: 86–97% true when strongly active, 7–10% elsewhere. The test of the LLM against our own explanations was
inconclusive by its fixed rule.

**15. Quiet replies are known but underused** ([A18](A18_quiet_replies.md)). When the refutation is neither a capture nor a check, the danger is written on the same square by the same parts, at about half the strength, and the
heads that usually pick it up look a third as much. The response per point of win probability is 0.62 of that to forcing replies in the 9M (0.30–1.10, not settled) and 0.53 in the 1M (0.21–0.99). One move later, as the
opponent, the network plays the quiet refutation in 90–96% of cases.

**16. The original Pawn uses the reply too** ([A19](A19_pawn.md)). Dubray's preprint on Pawn concludes that the reply carries almost no weight. On our cases Pawn responds at 66% of the static rate (our networks 69–71%) and holds the
danger on the same square, without being told attack relations. His tests take the reply on Pawn's own chosen line, where it seldom refutes the move; there the effect is small in every network.

## What is not understood

- **Whether replies are played out inside.** A15 rules out a "trouble if this piece moves" pattern and several squares-only shortcuts, not all learned rules.
- **The middle of the network.** Layers 3–10 hold 80 heads, most of them geometry readers or "distributed",
  and no single head matters much (ablation KL ≤ 0.04 each). What they compute together, for example how a
  consequence two moves ahead is (or is not) represented, is open. Head-level tools have reached their
  limit here; sparse features (A8) are the next step.
- **Inside the MLPs.** A9 says where they matter; what features the middle MLPs compute is open
  (transcoders not trained).
- **A targeted fix for dropped moves.** A10 locates the cause (the last MLP) but removing it costs 6 points
  overall; removing only the units behind its sacrifice penalty does not pay either (A13).
- **Why layer 1 is a lookup.** The optimiser-scale explanation (A2) is a hypothesis; testing it needs
  retraining.
- **How the follow-up is computed.** A11 shows it is represented and used, not which heads move it to the
  first move's to-square (Jenner et al. found a single such head in Leela).

## Phase B proposal: can an LLM read this network's reasoning from its activations?

> **On hold (2026-12-27, A12).** A free classifier test found that most of the mistake signal in the 9M's activations is
> also in the 1M's, so the mistake task below has little 9M-specific signal. Redesign before spending.
> The redesign is a ~$16 pilot that uses the Phase A findings as an answer key: [PILOT_PLAN.md](PILOT_PLAN.md), done: [PILOT_RESULTS.md](PILOT_RESULTS.md).

**Question.** On held-out positions, does an LLM given white-box information about the 9M network predict
what the network does, and especially its mistakes, better than an LLM given only the board, the move and
Stockfish's analysis? Positive or negative, the answer is publishable (Pando, CMU 2026, found that SAEs and
circuit tracing gave no reliable gain on small language models; no one has run this on a strong game network).

**Subject.** 9M main; 1M for transfer (do explanations built on one predict the other?). Model choice is the
user's; this is the default.

**Items** (all from splits Phase A did not use to choose features or tune anything):

| Task | Items | Source |
|---|---|---|
| T1 predict the network's move | 400 | val `reserve` split: 200 random, 200 where it disagrees with Stockfish |
| T2 predict whether it errs, and which wrong move | 400 | 200 mistakes + 200 correct, from `reserve` (catalogue extended) and puzzle `test` |
| T3 predict the effect of a one-piece edit | 450 | 300 flipping minimal pairs (puzzle `test` split; A5 method) + 150 non-flipping edits |
| T4 predict the effect of ablating cited features | 200 | from the features the arms cite |
| total | ~1,450 | |

**Arms** (what the predicting LLM sees, on top of the item):

| Arm | Sees |
|---|---|
| A control | board (FEN + diagram), legal moves, Stockfish's top lines and values |
| B features | A + the most active sparse features on the relevant squares, with LLM-written labels (A8 dictionaries, extended) |
| C attribution | A + gradient / relevance attribution of the move logits to squares and layers |
| D both | A + B + C |
| E leak check | A + features and attribution taken from a *different* position, to catch prompts that help without being about this network |

**Simulators.** Two strong LLMs (default Claude Opus 5.6 and Claude Sonnet 5.6), plus Claude Haiku 5.5 as
a cheap third reading of how much depends on model strength. We write the analysis plan, metrics and
significance tests down and commit them before any arm is scored.

**Feature labelling.** Label the features that occur on Phase B items (at most ~6,000 across 3 layers), each
from its top-activating positions, then score every label by how well it predicts activations on held-out
positions, against a random-feature baseline (the leela-sae failure mode).

**Cost (firm estimate).** Prices per million input/output tokens, from the current Claude API reference:

| Model | Input | Output |
|---|---|---|
| Opus 5.6 | $4 | $20 |
| Sonnet 5.6 | $2 | $10 |
| Haiku 5.5 | $0.10 | $0.50 |

The Message Batches API is 50% off; everything here is offline, so all of it can go through batches.
Assumptions per prediction call: 2,500 input tokens (instructions ~1,000 cached, board and arm material
~1,500) and 1,000 output tokens (low-effort thinking plus answer). 1,450 items × 5 arms = 7,250 calls per
simulator.

| Line | Tokens | Cost at list price | With Batches (−50%) |
|---|---|---|---|
| Opus 5.6, 7,250 calls | 18.1M in / 7.3M out | $218 | **$109** |
| Sonnet 5.6, 7,250 calls | 18.1M in / 7.3M out | $109 | **$54** |
| Haiku 5.5, 7,250 calls | 18.1M in / 7.3M out | $5 | **$3** |
| Feature labels + label scoring (Sonnet 5.6, ≤6,000 features, ~3.5K in / 0.6K out each) | 21M in / 3.6M out | $78 | **$39** |
| Pilot (100 items × 5 arms × 3 simulators, before the full run) | ~1.3M in / 0.5M out | ~$14 | **$7** |
| **Total** | | ~$424 | **~$212** |

Proposed cap: **$300** with Batches (40% contingency for re-runs and longer-than-assumed thinking). The pilot
measures the real tokens per call before the full run; if the per-call cost is more than 30% above the
assumption, we stop and re-estimate before continuing. Compute stays on this CPU: free, about a day of
wall-clock time for activations, attribution and more minimal pairs. Optional: about 1 GPU-hour (~$1–2
spot) to train dictionaries on all 13 layers and MLP transcoders, instead of three layers on CPU.

**What the user decides before Phase B:** the subject model (default 9M), the LLM budget (proposed cap
$300) and the simulator models; then the API key, requested through the session's credential form, only
after the go.
