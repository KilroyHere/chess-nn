# ray180 (sourced by gpu_box.sh; card experiments/cards/ray180.md): phase4.p4_full's exact flags and data
# (180M positions from lichess train_000-089, resident 16M, checkpoints every 2,000 steps) plus gated
# relation keys. Games are played afterwards on a CPU box together with p4_full, so both use one harness.
BEST="--heads 8 --rel-bias --legal-mask --pad-heads"
run keys180 --seed 0 --train "data/lichess/train_0[0-8][0-9].npz" --val data/lichess/val.npz data/cb/test_test.npz \
  --positions 180000000 --eval-every 10000 --puzzles-every 50000 --resident 16000000 --ckpt-every 2000 \
  $BEST --rel-graph keys
