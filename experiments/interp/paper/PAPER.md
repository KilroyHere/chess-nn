# The reply circuit: how a searchless chess transformer weighs the opponent's answer

*Draft, 27 December 2026. Models, data and code: the chess-nn repository. Experiment notes A1–A18 hold the full detail.*

## Abstract

A chess network that plays in one forward pass must judge whether the opponent can refute a move, without looking ahead by search. We ask how two such networks do it: a 9M-parameter transformer (2459 Elo in one
pass) and a 1M one (2347). We edit positions by moving a single bystander piece so that one specific reply stops working, and compare with an edit of the same piece that changes nothing.

Over 561 such cases the networks do use the reply. Turning it off raises the refuted move by 3.4 logits in the 9M (95% interval 3.1–3.7). The effect belongs to the move, not to the piece that makes it. We then trace a
circuit with four steps. Early heads, on the square where the reply lands, look back along the attack at the piece that will reply. MLPs there write a danger mark. Later heads read the mark from each square a move could
land on. The last MLPs there turn it into a verdict. On held-out cases 12 of 63 parts write 94% of the mark, and holding seven later heads at their "no danger" outputs removes 82% of its effect. On a second, fresh set the
writing half holds up fully, but the reading half is more spread out (37%). The 1M model has the same steps in other heads.

The circuit explains a weakness. When the refutation is quiet, neither a capture nor a check, the same parts mark the same square about half as strongly, and the heads that usually read the mark look at it a third as much.
Yet one move later, playing the opponent, both networks find that reply in about 90% of cases or more. They know the answer but do not bring all of it forward.

![Two boards. On the left Qxe6 allows Qd1 check and mate; on the right a pawn on d3 blocks it.](fig1_example.svg)

**Figure 1. The method on one position.** White's queen can take on e6, but it then stops guarding the back rank and 1...Qd1+ 2.Rxd1 Rxd1 is mate. Moving one pawn from g2 to d3 blocks the file. The 9M's probability for
Qxe6 goes from 4% to 70%. Its twin Qc3, which keeps the guard, stays near zero in both.

## 1. Introduction

Strong chess networks play well without search [1]. Several studies have asked whether they look ahead inside a single pass. In Leela Chess Zero, the squares of a player's *own* later moves matter causally for the first
move [2, 3]. The *opponent's* reply has been harder to pin down. Jenner et al. found that the squares of the second move are not similarly important, and offered two possible reasons: that the reply is usually obvious in their data, or that
"suppressing the opponent's best response doesn't reduce the quality of the 1st move" [2]. Cruz found opponent moves readable by probes "even when patching does not provide conclusive causal evidence" [3].

We first hit the same wall: in puzzles the network solves, erasing the reply's square did nothing (A11). The likely reason is the second one. In a solved puzzle the best reply does not refute the move, so there is
nothing to lose. The question needs positions where the reply *decides* whether the move is good, and an edit that changes only that.

**What we add**, as far as our literature search shows (Section 2):

1. A paired-edit test showing that the opponent's refutation is used causally, across hundreds of positions and with matched controls, and that its effect is specific to the move it punishes.
2. A circuit for it, down to heads and MLP layers, scored on positions not used to find it and repeated on a second network.
3. How one danger mark becomes a different message for each candidate move.
4. A mechanism for a known weakness: quiet refutations are written in the usual place, more faintly, and mostly missed by the usual readers.

We do **not** claim that the networks play moves out step by step. Everything here is also consistent with learned rules applied to all moves at once.

## 2. Related work

**Look-ahead in chess networks.** Jenner et al. [2] found causally important squares of future own moves in Leela, and a head that carries that information back. Cruz [3] extended this to later moves and alternative lines. We find
the same for our networks' own follow-up (A11), and address the reply, which these studies left open.

**Circuits in chess.** Lin et al. [4] decompose all of Leela's attention and MLPs into sparse features and follow reasoning pathways in case studies, including one where an opposing rook's cover of a square holds back a queen capture.
Their method is finer-grained than ours. Ours is narrower and statistical: one computation, many positions, held-out scores and random baselines.

**When good moves are dropped.** Sandmann et al. [5] show that correct puzzle solutions often appear in Leela's middle layers and are overridden late, and give causal evidence for safety priors. We see the same dropping, but in our
9M the last MLP is not a blunt prior: it raises sound sacrifices and lowers unsound ones (Section 5).

**The reply in small networks.** A December 2026 preprint on Pawn, a network of under one million parameters [6], argues that the opponent's reply is weakly represented and carries almost no weight in the choice. We could
read only its search listing, not the paper. Our 1M model is a different network, and our test finds that it does use the reply, though less than it should when the reply is quiet.

**Features and automatic explanations.** Sparse features for piece movement are known in Leela [4], and rule-like legal-move neurons in Othello networks [7]. LLM-written explanations scored by simulation go back to Bills et al. [8]. Skill
level shifts attention work deeper in a human-like chess transformer [9].

## 3. Setup

**Networks.** Both see 64 square tokens from the side to move's view, are trained on Stockfish evaluations and a teacher network, and score all from–to moves at once. The 9M has 13 layers of width 256 with 8 heads, the 1M has 14
layers of width 80. Every attention layer is *told* exact board relations (attacks, open lines, pins). They share training data, inputs and a teacher, so agreement between them is not fully independent evidence.

**Cases.** For a position we take a plausible move M whose best reply R, by Stockfish 16, refutes it: M loses at least 15 points of win probability, and R is the only real refutation. We then relocate one bystander piece, never M's,
R's or the best move's:

- a **rescue** edit stops R from refuting M;
- a **control** edit moves the same piece elsewhere, and R still refutes M.

In *reply* cases R does not land on M's square and M loses no material by static exchange, so M's own square gives no hint. In *static* cases R simply recaptures on M's square; they are the yardstick. A **twin** T is another move by
the same piece that R does not refute.

**Measures.** M's logit relative to other legal moves (or to the best move, where stated). For circuits we patch: run the rescue position but give one part its output from the original position, and see how much of M's rise disappears.
Intervals are 95% bootstraps over cases.

**Rules fixed in advance.** For each experiment, the pass marks and the split between finding and scoring were committed to the repository before the results. This is our own record, not an external registration, and later experiments were
designed after seeing earlier ones. Analyses added afterwards are marked as such in the notes and here.

## 4. Results

### 4.1 The reply is used

| Rescue − control | 9M | 1M |
|---|---|---|
| Rise of M against the best move, logits (561 reply cases) | **+3.41** (3.12–3.73) | +3.14 (2.86–3.45) |
| Cases in which M rises | 89% | 87% |
| Response per point of win probability, relative to static cases | 71% (64–80) | 69% (61–78) |

M becomes the preferred move in 38% of cases after the rescue, where Stockfish prefers it in 43% (before: 9%). A stricter cut, added later, keeps only replies that do no harm if M is not played (164 cases). M still rises, by +1.95 (1.49–2.37).

**It belongs to the move.** When the reply is switched off, M rises and its twin does not: the difference is +1.87 (1.41–2.34) over 123 cases. Some twins differ from M in an obvious way, such as guarding the reply's square. So we built 148 fresh cases where
none of the obvious cues we listed separates the two. The difference is still +1.15 (0.80–1.52) in the 9M and +0.94 (0.61–1.28) in the 1M. This signal is often too weak: on the original boards the 9M prefers the refuted move to its twin
in 40% of these cases, and Stockfish never does.

### 4.2 Where the danger sits

![Line chart by layer. Restoring the reply's landing square undoes up to 95% after layer 7; our move's landing square takes over by layer 11.](fig3_where.svg)

**Figure 2. The danger builds on the square where the reply lands, then passes to the square where our move lands.** Share of M's rise undone by giving one square its original content back, 9M, 164 strict cases. Bars are 95% intervals.

The square the reply starts from carries nothing (−8% to −4%), nor do unrelated squares. In the 1M the peak on the reply's square is 92%, after layer 9.

### 4.3 The circuit

![Diagram of four steps across the 13 layers.](fig2_circuit.svg)

**Figure 3. The four steps in the 9M.**

1. **See the attacker.** Heads L1.2, L2.4, L4.6, L6.8 and L7.1 (layer.head) look from the reply's landing square back to the piece that will reply. They give 35–64% of their attention to squares linked by a told attack relation, which are 8% of
   the board. When the reply is blocked, their attention to the attacker falls from 13–32% to 6–11%.
2. **Mark the danger.** The MLPs of layers 4–7 on that square. Those of layers 7 and 6 are the largest single parts (20% and 12%).
3. **Read the mark.** Heads L8.5, L10.8, L9.7, L9.8, L12.5, L11.4 and L13.5 look there from the square our move lands on. Most of them are drawn by the square's *content*, not its position or a told relation. The strongest gives it 26% of its
   attention when the reply works and 10% when it does not.
4. **Judge.** Mostly the last MLPs on our move's landing square.

![Two line charts of share reproduced against number of parts.](fig4_parts.svg)

**Figure 4. Few parts write the danger; reading it takes more.** Parts were ranked on one half of the cases and scored on the other, and on the fresh cases of Section 4.1. Shares can pass 100% because parts can also oppose each other.

| Test, on cases not used to choose the parts | 9M held-out | 9M fresh | 1M held-out | 1M fresh | Random parts |
|---|---|---|---|---|---|
| Top 12 parts write the mark | **94%** (89–100) | 107% (97–118) | 97% (90–104) | 151% (119–199) | 5% |
| Top 8 connections carry it | **57%** (51–63) | 32% (22–42) | 66% (60–72) | 42% (30–54) | 2–3% |
| Effect removed by holding the reading heads at "no danger" | **82%** (71–96) | 37% (25–50) | 90% (79–103) | 52% (37–71) | 5–6% |

All pre-set marks (at least 50%, and three times random) are met on the held-out half in both models. On the fresh cases the two reading rows mostly fall short: the writing half of the circuit is firm, the reading half more spread out than the held-out half suggests.

### 4.4 One mark, a different message for each move

Heads read the danger from every square a move could land on, not only from M's. So why does only M suffer? We swapped the messages that M's and T's landing squares receive.

![Bar chart of the drop in each move's logit with its own or the other's message.](fig5_messages.svg)

**Figure 5. Most of the difference is in the message, the rest in how the square reads it.** Drop in a move's logit when the danger message is sent to its landing square, 147 fresh cases.

- **The message differs.** With the twin's message the punished move loses 0.15 instead of 0.68. What a head picks up at the danger square is the same for every onlooker, so messages can differ only in how strongly each head looks. Heads are tuned to
  different geometry: L9.7 gives the danger square 28% of its attention from a knight's move away and 2% or less along lines, others look along lines, others from almost anywhere.
- **The reading differs too.** Given the punished move's message, the twin falls about half as far (48%, 36–61). What makes the square react less is not identified.
- **MLPs make the verdict.** Holding the MLPs on the two landing squares removes 90% of the difference (86–94), the last three layers alone 76%.
- **No short list of heads.** Eight heads chosen on one set close 46% of the gap on another in the 9M. In the 1M such a choice does not carry over.

### 4.5 Quiet refutations: known, marked faintly, mostly missed

![Paired bars for quiet and forcing replies in both models.](fig6_quiet.svg)

**Figure 6. Quiet against forcing replies,** 106 and 130 test cases.

- **The mark is in the same place, made by the same parts.** It sits on the reply's landing square, not on the piece the reply threatens. The 12 writers found earlier produce all of the quiet effect, and 10 of 12 are chosen again when we search on quiet cases.
- **It is fainter:** about half as strong, for a similar gain in win probability.
- **The usual readers look away.** The main ones give the square about a third of the attention. They seem tuned to a piece about to be taken, and here the square is empty. Other heads do part of the work, but most of them watch the square whether or not
  there is danger.
- **The knowledge is there.** Given the position one move later, the 9M plays the quiet refutation in 92% of cases (87–97) and the 1M in 90% (84–95).

Is the whole response weaker? Per point of win probability it is 0.53 of the forcing one in the 1M (0.21–0.99), which meets our pre-set mark, and 0.62 in the 9M (0.30–1.10), which **does not**. Pooling all cases puts both below 1 (0.66, 0.44–0.92, and 0.60, 0.38–0.86), but
that was not the planned test.

## 5. Around the circuit

**The last MLP is a check, not a veto.** Over 991 pairs of a sound and an unsound sacrifice in the same position, the 9M's last MLP moves sound ones by +4.2 logits and unsound ones by −1.6 (338 test pairs). Among sacrifices the network already took seriously,
separation of sound from unsound rises from an AUC of 0.73 to 0.88. We had first read this part as a safety prior, because we had looked only at failures.

**Candidate-move features.** We gave an LLM (Claude Opus 5.6) measurements of five influential layer-8 sparse features that our own labels had missed, and asked what drives them. It said they mark squares that a given kind of piece can move to. On 1,000 new boards that holds for four of
the five when the feature is strongly active: our bishop 93%, our knight 86%, their knight 94%, our pawn's push 97%, against 7–10% of squares in general. Removing the bishop and knight features lowers exactly those moves. Such features are known in Leela [4]; what we add is the causal check, the
opponent's side, and how they were found.

**A caution on LLM explanations.** Shown the same cases with *shuffled* numbers, the LLM still wrote specific, plausible explanations, with an average confidence of 50 out of 100 (82 on real numbers), and once 93. Explanations from shuffled numbers predicted new cases worse than no explanation at all. The
planned comparison with our own explanations was inconclusive: our test cases gave too much away. Explainer, reader and much of our analysis were the same kind of model.

## 6. What we got wrong along the way

We list these because each came from a method others may use.

| We first wrote | What corrected it |
|---|---|
| The reply is readable but not used | We had tested only puzzles where the reply does not refute the move |
| The last MLP is a safety prior that vetoes sacrifices | We had looked only at failures; ordinary positions show it separates good from bad |
| The reading heads look equally from punished and unpunished moves | True on average, false case by case |
| Quiet replies bypass the circuit | Only the reading half differs |
| Influential features match no simple concept | Our 21 labels had none of the form "this piece can move here" |

## 7. Limitations

- **Selected positions.** One clear refutation, stopped by moving one piece. Messier positions, long combinations and replies that work only together are not covered. M came from the 9M's own top choices.
- **Two related networks,** both told the board's attack relations. A network that must learn them may do step 1 differently. We did not test Leela.
- **Patching.** Swapping parts between similar boards keeps activations realistic, but parts can stand in for each other, and an MLP's output includes what earlier heads brought in. The four steps are an order of events, not a clean division of credit.
- **Shares are ratios** and noisy for the smaller sets. The fresh cases (147) and the quiet test cases (106) are the weakest links.
- **Many tests on shared data.** The 561 reply cases served several experiments. Only the held-out halves and the fresh sets are clean.
- **Not shown:** that moves are played out internally, or that training on quiet refutations would help.
- **The literature check** covers what we could find and read by December 2026. We read refs. 2–5 and 9 in part, and only the search listing of ref. 6.

## 8. Reproducing this

Everything ran on four CPU cores, except the LLM calls ($11.11 at list price). Figures are drawn from the result files by `tools/paper_figures.py`.

| Section | Note | Code |
|---|---|---|
| 4.1 | [A14](../A14_reply_test.md), [A15](../A15_lookahead_or_pattern.md) | `reply_data.py`, `reply_test.py`, `reply_strict.py`, `twin_test.py`, `deeper_test.py` |
| 4.2, 4.3 | [A14](../A14_reply_test.md), [A16](../A16_reply_circuit.md) | `reply_strict.py`, `reply_circuit.py` |
| 4.4 | [A17](../A17_per_move.md) | `per_move.py`, `per_move_heads.py` |
| 4.5 | [A18](../A18_quiet_replies.md) | `quiet_data.py`, `quiet_test.py`, `quiet_desc.py` |
| 5 | [A13](../A13_safety_bias.md), [pilot](../PILOT_RESULTS.md) | `safety_pairs.py`, `pilot.py`, `move_features.py` |

## References

1. Ruoss et al. *Grandmaster-Level Chess Without Search.* 2024. [arXiv:2402.04494](https://arxiv.org/abs/2402.04494)
2. Jenner, Kapur, Georgiev, Allen, Emmons, Russell. *Evidence of Learned Look-Ahead in a Chess-Playing Neural Network.* NeurIPS 2024. [arXiv:2406.00877](https://arxiv.org/abs/2406.00877)
3. Cruz. *Understanding the learned look-ahead behavior of chess neural networks.* 2025. [arXiv:2505.21552](https://arxiv.org/abs/2505.21552)
4. Lin et al. *Tracing the Thought of a Grandmaster-level Chess-Playing Transformer.* 2026. [arXiv:2604.10158](https://arxiv.org/abs/2604.10158)
5. Sandmann, Lapuschkin, Samek. *The Algorithm Is Not the Behavior: Learned Priors Override Look-Ahead in a Chess-Playing Neural Network.* NeurIPS 2026. [arXiv:2508.21380](https://arxiv.org/abs/2508.21380)
6. *Right Board, Wrong Move: A STAR Reading of a Small Chess Transformer.* Preprint, December 2026. [preprints.org 202612.1122](https://www.preprints.org/manuscript/202612.1122) (listing only)
7. Singh, Wen, Medicherla, Karvonen, Rager. *Automatically Finding Rule-Based Neurons in OthelloGPT.* 2025. [arXiv:2511.00059](https://arxiv.org/abs/2511.00059) (abstract only)
8. Bills et al. *Language models can explain neurons in language models.* OpenAI, 2023. [link](https://openai.com/index/language-models-can-explain-neurons-in-language-models/)
9. Litman. *Increasing Skill Level Recruits Deeper Attention Layers in a Frozen Chess Transformer.* 2026. [arXiv:2609.23917](https://arxiv.org/abs/2609.23917)
