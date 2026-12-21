# Inside the 9M model: what holds up at scale

Model: `weights/n9_full_ema` (8,661,747 parameters, 13 layers × 8 heads, width 256). Data: random
positions from the Lichess validation set, with Stockfish's move distribution. Tools:
`tools/attn_analysis.py` (attention split into its three parts, 1,000 positions) and
`tools/interp_study.py` (ablations on 2,000 positions; probes on 1,500, scored on 300 held out; lens on
300 held out). Raw numbers: `attn_n9_val1000.txt`, `study_n9.json`, `study_n9_tables.md`.

Starting point: a hand analysis of ten positions from one game played against the site (one opening
line, top-3 squares read off the attention view). Each of its claims is tested below.

## Summary

1. **The network leans on what it is told.** Removing the relation input (attacks, defences, clear
   lines, pins) from every layer drops agreement with Stockfish's best move from 57.6% to 17.2%;
   removing the learned per-offset position table drops it to 34.3%; both, 12.7%.
2. **Layer 1 is where it all enters.** Two layer-1 heads carry the network: mean-ablating head 7
   costs 36 points of agreement, head 6 costs 19. No head in layers 2–13 costs more than 2.6 points;
   the later layers are highly redundant head by head.
3. **The geometric heads are real but mostly built in.** Last-layer heads 1, 3 and 8 put 48%, 29% and
   45% of their attention on knight offsets, the own file behind, and diagonal neighbours (chance:
   7.7%, 2.3%, 4.7%). The two bias terms alone reproduce almost all of it; head 1 is largely reading
   the "knight's jump" relation it is given (43% from that input alone, 8% from content alone).
4. **Head 5 tracks the queen, not the d1 square.** In 546 positions where the queen has left d1,
   head 5 sends 17.5% of its attention to the queen's square and 2.0% to d1 (uniform: 1.6%). It is a
   content head, close to what content alone produces, so this is learned, not built in.
5. **Early layers prefer captures, but less than the logit lens suggests.** Read with the final
   output head, layer 1's top move is a capture 64% of the time (Stockfish's best move: 26%). With a
   tuned lens (a learned map per layer), it is 46%, and by layer 4 it is 33%. Half of the apparent
   early greed is an artefact of reading early layers with the wrong head; the rest is real and gone by
   about layer 7.
6. **The threat map is there from layer 1, not layer 7.** A linear probe reads "attacked by the
   opponent" and "defended by own pieces" from the residual stream at balanced accuracy 1.00 from
   layer 1 on (0.70 at the embeddings), then lets it decay to 0.94 and 0.91 by layer 13 as the last
   layers turn to choosing a move. Check is readable from layer 2.
7. **The move forms gradually.** The to-square of Stockfish's move is readable at 0.52 at layer 1 and
   0.71 by layer 12. With the tuned lens, half of the final top moves are already the top move at
   layer 4; with the logit lens only at layer 9.

## The hand analysis, claim by claim

| Claim | Verdict | Evidence |
|---|---|---|
| Head 1 is a knight-jump detector, piece-agnostic | **True, but built in** | 48% on knight offsets vs 7.7% chance; relation input alone gives 43%, content alone 8%. The knight relation holds between any two squares a knight's move apart, whatever stands there, which is why kings and pawns showed it too. |
| Head 3 anchors down the own file | **True, mostly built in** | 29% vs 2.3%; position table and relation input together give 21%; content adds the rest. |
| Head 8 watches diagonal neighbours | **True, built in** | 45% vs 4.7%; position table 18% and relation input 21% alone, content 5%. |
| Head 5 is a queen hub | **True, and learned** | 17.5% to the queen's square vs 2.0% to d1 once the queen has moved; lift on the own queen 9.7×. |
| Head 7 tracks the back rank and castling | **Not supported** | Over many positions its strongest lift is on own pawns (2.7×); it attends away from the piece's own reach (1.8% vs 6.7%). The back-rank pattern belonged to the opening positions sampled. |
| Head 2 tracks candidate destinations | **Weak** | Only 9.5% of its attention lands on the squares the piece reaches (chance 6.7%); it attends to own minor pieces and the queen (lift 3.3–4.4×). |
| Head 4 is diffuse context | **True** | Flattest head in the last layer (entropy 3.48); almost all content (distance to content-only 0.07). |
| Layer 1 attends to its own square | **True, one head** | Head 7 of layer 1 puts 60% on the own square; averaged over heads that is the 10–13% seen. Ablating that head costs 36 points: it is the most important head in the network. |
| Layer 7 brings in long-range threats | **Not supported** | Threats are fully readable from layer 1 (the relation input delivers them); nothing special happens at layer 7. |
| Early layers are tactically greedy | **Partly** | Real but halved by a tuned lens; see summary point 5. |
| Depth acts as implicit search pruning | **Open** | Consistent with the lens curves, but a claim about mechanism; it needs causal tests (patching early-layer states into late layers on positions where a tempting capture loses). |

## Caveats

- Ablations replace a head's output with its average over the sample (mean ablation). Heads can
  compensate for each other, so a small effect is not proof a head is unimportant.
- Probes show information can be read out linearly, not that the network uses it. The embedding
  layer is the control: piece identity and material are readable there by construction.
- The tuned lens is trained on 1,200 positions for 250 steps per layer; a longer fit could move the
  early-layer numbers further.
- The residual stream grows to very large values (a typical square's vector has length about 75,000
  after layer 1 and 1.7 million after layer 13; nearly all entries exceed 1,000 by the last layer).
  This is spread over all dimensions, not a few outliers. The pre-norm design makes the network
  indifferent to the scale, but activations cannot be stored in float16 (the browser models keep
  float16 weights and compute in float32), and probes must standardise their inputs.
