# Goal150 pilot P3 (sourced by gpu_box.sh, one box): does a second pass over the data cost much? The long
# student run would see each of the 254M positions 2-3 times. Here at 20M positions seen, deep10 + KD
# (keys180, weight from P2), seed 0 and 1:
#   ep2: 10M unique positions (lichess_l shards 0-4) seen twice   vs   the P2 arm (20M unique, seen once)
BEST="--heads 8 --rel-bias --legal-mask --pad-heads"
D=data/lichess_l
C="--val $D/val.npz --positions 20000000 --ckpt-every 2000 $BEST"
A="--rel-graph keys --no-gab --layers 10 --mlp-mult 1.9 --teacher data/models/keys180_final --kd-weight ${KDW:-0.5}"
export PAWN_BATCH=pilot20c
for s in 0 1; do
  run ep2_s$s --seed $s --train $D/train_000.npz $D/train_001.npz $D/train_002.npz $D/train_003.npz $D/train_004.npz $C $A
done
