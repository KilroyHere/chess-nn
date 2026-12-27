# A19. Does the original Pawn use the opponent's reply?

## Design (written 2026-12-27, before any result)

Dubray (*Right Board, Wrong Move*, December 2026) studies Pawn (0.94M parameters, 8 × 96, no told board relations) and finds that the opponent's reply "carries almost no weight in the choice": blanking, resampling or
patching the reply's square barely changes the move's probability. A14 finds that our networks do use the reply. Two explanations: the networks differ, or the tests do. His tests take the reply on Pawn's *own chosen line*,
where it seldom refutes the move; that is also where our A11 found nothing. Here Pawn gets our test, and all networks get his.

**Networks.** Pawn as released (weights from this repository's history, `2d2863b^`); `keys180_final` (ours, 0.98M, about the same number of training positions as Pawn, told relations, no teacher); `l1long_d14_ema`; `n9_full_ema`.

**Tests and rules**
1. *Our test* (A14's 561 reply and 268 static cases): rescue − control of M against the best move. **Pawn uses the reply** if this is above 0 (95% interval) and its response per point of win probability is ≥ 25% of the
   static one; below 10%: *effectively not*; between: *weakly*. The same marks as A14 rule 1.
2. *Where*: give R's landing square its original content in the rescue run, by layer. **Held on the landing square** if some layer undoes ≥ 10% of M's rise, with the interval above two matched other squares.
3. *His test*: replace one square's token by its average for that square (blanking), after each layer, on the original boards. (a) The network's own top move and the square of its own best answer to it. (b) The refuted
   move M and the square where R lands. **The tests differ** if in Pawn (a) stays within 0.1 of a matched control square while (b) raises M's log-probability above its control.
4. *One move later*: how often each network, as the opponent, plays R.

The cases were chosen with the 9M's top moves, so M may be less tempting to the other networks. Logits are on different scales, so networks are compared by ratio to static cases only.
