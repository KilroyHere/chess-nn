# recur20 + ray20 (sourced by gpu_box.sh): 10 arms x 2 seeds at 20M positions, one run at a time per box
# (the 20M training set is held on the GPU, ~10 GB). Four boxes; PAWN_PART picks this box's queue:
#   s0a/s1a: base20 heads2_20 rec2 recvar ray_nogab      s0c/s1c: ray_bias ray_mask_vis ray_mask_xray ray_keys refine
# PAWN_BATCH is set per run so each lands in its own registry batch (recur20 or ray20).
BEST="--heads 8 --rel-bias --legal-mask --pad-heads"
D=data/lichess_l
C="--train $(ls $D/train_*.npz | tr '\n' ' ') --val $D/val.npz --positions 20000000 --ckpt-every 2000 $BEST"
s=${PAWN_PART:1:1}
R="--prelude 2 --core 4"
rb() { PAWN_BATCH=recur20 run "$@"; }
yb() { PAWN_BATCH=ray20 run "$@"; }
case ${PAWN_PART:2:1} in
a)
  rb base20_s$s --seed $s $C
  rb heads2_20_s$s --seed $s $C --line-mode heads --line-len 2
  rb rec2_s$s --seed $s $C $R --iters 2
  rb recvar_s$s --seed $s $C $R --iters 4 --iters-train 1-4 --bptt 2 --eval-iters 1,2,4,8
  yb ray_nogab_s$s --seed $s $C --rel-graph bias --no-gab --dim 104
  ;;
c)
  yb ray_bias_s$s --seed $s $C --rel-graph bias
  yb ray_mask_vis_s$s --seed $s $C --rel-graph mask --rel-mask vis:2
  yb ray_mask_xray_s$s --seed $s $C --rel-graph mask --rel-mask vis:2,xray:1
  yb ray_keys_s$s --seed $s $C --rel-graph keys
  rb refine_s$s --seed $s $C $R --iters 3 --line-mode refine --line-len 3 --line-pvs 5 --eval-iters 2,3,6
  ;;
*) echo "unknown PAWN_PART=$PAWN_PART"; exit 1 ;;
esac
# Speed check (box s0c only): every arm alone on this one GPU, 600 steps; rate between steps 200 and 600.
if [ "$PAWN_PART" = s0c ] && [ ! -e out/speed.done ]; then
  S="--seed 0 --train $D/train_000.npz --val $D/val.npz $BEST --positions 615000"; mkdir -p speed
  for a in "base:" "heads2:--line-mode heads --line-len 2" "rec2:$R --iters 2" \
           "recvar:$R --iters 4 --iters-train 1-4 --bptt 2" "ray_nogab:--rel-graph bias --no-gab --dim 104" \
           "ray_bias:--rel-graph bias" "ray_mask_xray:--rel-graph mask --rel-mask vis:2,xray:1" \
           "ray_keys:--rel-graph keys" "refine:$R --iters 3 --line-mode refine --line-len 3 --line-pvs 5"; do
    PAWN_BATCH=speed20 $PY -m pt.train --name speed_${a%%:*} $S --out speed ${a#*:} > logs/speed_${a%%:*}.txt 2>&1
  done
  nvidia-smi --query-gpu=name,memory.total --format=csv > logs/speed_gpu.txt
  touch out/speed.done
fi
