# Goal150 T4: distillation teacher (sourced by gpu_box.sh on one L40S box). 3.99M params: keys relations
# + GAB, 10 layers x 192, 8 heads. All 254M Lichess positions (train_000-125), one pass, same optimiser
# and schedule as keys180. Then its policy for every train shard (pt/teacher_label.py, EMA weights),
# each uploaded as data/lichess_t/train_XXX.npz through the box's presigned PUTs.
BEST="--heads 8 --rel-bias --legal-mask --pad-heads"
export PAWN_BATCH=teacher
run t4 --seed 0 --train data/lichess/train_*.npz --val data/lichess/val.npz data/cb/test_test.npz --positions 254000000 \
  --eval-every 10000 --puzzles-every 50000 --resident 16000000 --ckpt-every 2000 $BEST --rel-graph keys --dim 192 --layers 10
[ -e out/t4.done ] || exit 1
mkdir -p lichess_t
for f in data/lichess/train_*.npz; do
  n=$(basename $f)
  [ -e lichess_t/$n.up ] && continue
  $PY -m pt.teacher_label out/t4_ema $f --out lichess_t >> logs/t4_label.txt 2>&1 && putf lichess_t/$n lichess_t/$n && touch lichess_t/$n.up && rm lichess_t/$n
done
ls lichess_t/*.up | wc -l > logs/t4_label_count.txt
