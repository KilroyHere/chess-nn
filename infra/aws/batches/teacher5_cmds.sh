# Goal150 T5: a bigger distillation teacher (sourced by gpu_box.sh on one L40S box). keys relations + GAB,
# 12 layers x 256, 8 heads: 8,221,481 params (T4: 3,989,561 at 10 x 192). Same optimiser and schedule,
# all 254M Lichess positions, T5_POS positions seen. Labels are not precomputed: students distil from it
# online (--teacher), which costs less than a 3-hour labelling pass on this box.
BEST="--heads 8 --rel-bias --legal-mask --pad-heads"
export PAWN_BATCH=teacher5
run t5 --seed 5 --train data/lichess/train_*.npz --val data/lichess/val.npz data/cb/test_test.npz --positions __POS__ \
  --eval-every 10000 --puzzles-every 50000 --resident 16000000 --ckpt-every 2000 $BEST --rel-graph keys --dim 256 --layers 12
