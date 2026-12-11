# Goal150 pilot P6 (sourced by gpu_box.sh, one box, both seeds): does a stronger teacher lift the student?
# P4's d14k8 (deep14 + KD 0.8 from keys180: 1M params, 77.9% puzzles) reached 2233, ~45 below its teacher.
# d14t4 = the same student with T4 (4M params, 83.1% puzzles, policy loss 1.355 vs 1.452) as the teacher.
# Success: +25 Elo over d14k8 -> teacher strength is the lever (justifies a bigger T5 teacher).
BEST="--heads 8 --rel-bias --legal-mask --pad-heads"
D=data/lichess_l
C="--train $(ls $D/train_*.npz | tr '\n' ' ') --val $D/val.npz --positions 20000000 --ckpt-every 2000 $BEST"
export PAWN_BATCH=pilot20f
for s in 0 1; do
  run d14t4_s$s --seed $s $C --rel-graph keys --no-gab --layers 14 --dim 80 --teacher data/models/t4_ema --kd-weight 0.8
done
