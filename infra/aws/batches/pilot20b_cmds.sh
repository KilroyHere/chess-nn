# Goal150 pilot P2 (sourced by gpu_box.sh, one box, both seeds): are depth (deep10) and distillation
# additive, and is a higher KD weight better? Teacher keys180 (online), 20M positions, as P1.
#   dk5: deep10 + KD weight 0.5     dk8: deep10 + KD weight 0.8
BEST="--heads 8 --rel-bias --legal-mask --pad-heads"
D=data/lichess_l
C="--train $(ls $D/train_*.npz | tr '\n' ' ') --val $D/val.npz --positions 20000000 --ckpt-every 2000 $BEST"
A="--rel-graph keys --no-gab --layers 10 --mlp-mult 1.9 --teacher data/models/keys180_final"
export PAWN_BATCH=pilot20b
for s in 0 1; do
  run dk5_s$s --seed $s $C $A --kd-weight 0.5
  run dk8_s$s --seed $s $C $A --kd-weight 0.8
done
