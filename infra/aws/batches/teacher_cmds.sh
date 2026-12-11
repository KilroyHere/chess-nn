# Goal150 T4: distillation teacher (sourced by gpu_box.sh on one L40S box). 3.99M params: keys relations
# + GAB, 10 layers x 192, 8 heads. All 254M Lichess positions (train_000-125), one pass, same optimiser
# and schedule as keys180. Then precomputes its policy for every train shard (pt/teacher_label.py) and
# uploads them as data/lichess_t/ (via the results upload of out/lichess_t is too big: see below).
BEST="--heads 8 --rel-bias --legal-mask --pad-heads"
export PAWN_BATCH=teacher
run t4 --seed 0 --train data/lichess/train_*.npz --val data/lichess/val.npz data/cb/test_test.npz --positions 254000000 \
  --eval-every 10000 --puzzles-every 50000 --resident 16000000 --ckpt-every 2000 $BEST --rel-graph keys --dim 192 --layers 10
