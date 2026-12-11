# Goal150 T4b: a second pass for the T4 teacher (sourced by gpu_box.sh on one L40S box). Starts from T4's EMA
# weights (fresh optimiser, same WSD schedule: re-warm, hold, decay), 254M more positions in a new order.
# Then its policy for every train shard, uploaded as data/lichess_t2/train_XXX.npz.
BEST="--heads 8 --rel-bias --legal-mask --pad-heads"
export PAWN_BATCH=teacher2
run t4b --seed 1 --init data/models/t4_ema --train data/lichess/train_*.npz --val data/lichess/val.npz data/cb/test_test.npz \
  --positions 254000000 --eval-every 10000 --puzzles-every 50000 --resident 16000000 --ckpt-every 2000 $BEST \
  --rel-graph keys --dim 192 --layers 10
[ -e out/t4b.done ] || exit 1
mkdir -p lichess_t2
for f in data/lichess/train_*.npz; do
  n=$(basename $f)
  [ -e lichess_t2/$n.up ] && continue
  $PY -m pt.teacher_label out/t4b_ema $f --out lichess_t2 >> logs/t4b_label.txt 2>&1 && putf lichess_t2/$n lichess_t2/$n && touch lichess_t2/$n.up && rm lichess_t2/$n
done
ls lichess_t2/*.up | wc -l > logs/t4b_label_count.txt
