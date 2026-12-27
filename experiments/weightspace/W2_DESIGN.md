# W2: strengthen the path that carries "this reply refutes that move"

*Written 2026-12-27 while the W1 games were running, before any W2 measurement.*

**What is known.** What a reply would hit is worked out on the reply's landing square (9M: layers 3-7), handed to the landing square of our own
move (layers 8-11), and turned into a verdict by the last MLP (A14). It is move-specific (A15), and the network still prefers the refuted move in 40% of A15b's cases.

**A warning built into the design.** Those cases were chosen because the network found a bad move tempting, so "too weak" there may be selection, not a
general fault. Across all positions 23 static concepts turned out to be weighed correctly. W2 has to help on ordinary positions, not only on those cases.

## Steps

1. **Locate (forward passes).** On half of A14's 561 reply cases (even rows), in the rescue run, replace only what each head in layers 6-12 carries from the
   reply's landing square to our move's landing square by its value from the original board. Rank heads by how far the move's logit drops; check the ranking on
   the other half. Keep the heads that hold up (at most 6).
2. **Read the signal.** For each kept head, v = the mean difference (original - rescue) of its output at our landing square, unit length.
3. **Go / no-go before editing.** Over ordinary fit positions, take each legal move's signal (head output at its landing square, along v, centred) as a concept in
   the calibration test of `tools/ws_bias.py`. This says whether the signal is under-weighted in general, and with which sign.
4. **Edit.** For the kept heads, proj_h += a (proj_h v) v^T: a rank-one change that amplifies the refutation component and leaves the rest of the head alone.
   a in {0.25, 0.5, 1}. Tried whatever step 3 says; step 3 is the prediction it is judged against.
5. **Controls.** The same edit along random unit directions (3 draws) and with a = -0.5.

## Rules

- *Mechanism works* if on A15b's 148 cases (not used in steps 1-4) the move-minus-twin logit on the original board falls, interval below 0, by more than any random direction does.
- *Network improves* if on dev rows 0-8,000 cross-entropy falls with its interval clear of 0 and regret does not rise. Only then does it get one `test` score and
  4,000 games against the unedited model on the same openings as W1.
- Mechanism yes, network no: the signal is already weighed about right on average, and more lookahead would have to be computed, not amplified. W2 stops there
  and the finding is reported.
