# Goal150 pilot P1 (sourced by gpu_box.sh): 3 arms x 2 seeds at 20M positions, same data and flags as
# ray20's ray_keys (the control, reused: ray20.ray_keys_s0/s1). PAWN_PART=s0|s1 picks the seed.
#   deep10: keys relations, GAB removed, 10 layers x 96 (MLP x1.9)   972,329 params
#   deep14: keys relations, GAB removed, 14 layers x 80               981,889 params
#   kd20:   ray_keys + distillation from keys180 (half of the policy target from its policy)
BEST="--heads 8 --rel-bias --legal-mask --pad-heads"
D=data/lichess_l
C="--train $(ls $D/train_*.npz | tr '\n' ' ') --val $D/val.npz --positions 20000000 --ckpt-every 2000 $BEST"
s=${PAWN_PART:1:1}
export PAWN_BATCH=pilot20
run deep10_s$s --seed $s $C --rel-graph keys --no-gab --layers 10 --mlp-mult 1.9
run kd20_s$s --seed $s $C --rel-graph keys --teacher data/models/keys180_final --kd-weight 0.5
run deep14_s$s --seed $s $C --rel-graph keys --no-gab --layers 14 --dim 80
