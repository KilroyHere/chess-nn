# Goal150 pilot P4 (sourced by gpu_box.sh, one box): settle the long run's configuration while T4 trains.
# Reference: P2 dk8 (deep10 + KD 0.8, keys180 teacher) = 2226 mean.
#   d14k8:  deep14 (14 x 80, no GAB) + KD 0.8   -> does depth 14 keep its +28 over depth 10 under KD?
#   d10k10: deep10 + KD 1.0 (teacher target only) -> does the KD-weight trend continue past 0.8?
BEST="--heads 8 --rel-bias --legal-mask --pad-heads"
D=data/lichess_l
C="--train $(ls $D/train_*.npz | tr '\n' ' ') --val $D/val.npz --positions 20000000 --ckpt-every 2000 $BEST"
T="--rel-graph keys --no-gab --teacher data/models/keys180_final"
export PAWN_BATCH=pilot20d
for s in 0 1; do
  run d14k8_s$s --seed $s $C $T --layers 14 --dim 80 --kd-weight 0.8
  run d10k10_s$s --seed $s $C $T --layers 10 --mlp-mult 1.9 --kd-weight 1.0
done
