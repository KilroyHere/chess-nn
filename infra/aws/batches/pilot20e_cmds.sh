# Goal150 pilot P5 (sourced by gpu_box.sh, one box, both seeds): does depth keep paying past 14 layers?
# deep10 -> deep14 gave +28 Elo at equal parameters. d18k8 = 18 layers x 72 (MLP x1.9, no GAB, keys
# relations, 995,861 params) + KD 0.8 from keys180, against P4's d14k8 (14 x 80, 981,889).
# Success: +25 Elo over d14k8 on the seed mean; stop (don't use) if its policy loss is worse than d14k8's.
BEST="--heads 8 --rel-bias --legal-mask --pad-heads"
D=data/lichess_l
C="--train $(ls $D/train_*.npz | tr '\n' ' ') --val $D/val.npz --positions 20000000 --ckpt-every 2000 $BEST"
export PAWN_BATCH=pilot20e
for s in 0 1; do
  run d18k8_s$s --seed $s $C --rel-graph keys --no-gab --layers 18 --dim 72 --mlp-mult 1.9 --teacher data/models/keys180_final --kd-weight 0.8
done
