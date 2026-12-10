# raystack20 (sourced by gpu_box.sh; card experiments/cards/raystack20.md): gated relation keys with GAB
# removed, 2 seeds at 20M positions, same data/flags as recur20/ray20 (controls: base20, ray_nogab, ray_keys).
BEST="--heads 8 --rel-bias --legal-mask --pad-heads"
D=data/lichess_l
C="--train $(ls $D/train_*.npz | tr '\n' ' ') --val $D/val.npz --positions 20000000 --ckpt-every 2000 $BEST"
for s in 0 1; do
  run ray_stack_s$s --seed $s $C --rel-graph keys --no-gab --dim 104
done
