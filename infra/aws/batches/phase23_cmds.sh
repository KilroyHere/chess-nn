# Phase 2 + 3 commands (sourced by gpu_box.sh, which defines run()).
# BEST is the combined Tier-1 configuration chosen from Phase 1.
BEST="--heads 8 --rel-bias --legal-mask"
L2="--train data/lichess/train_000.npz --val data/lichess/val.npz --positions 2000000"
LV="--val data/lichess/val.npz data/cb/test_test.npz"
L20="--train data/lichess/train_00[0-9].npz --val data/lichess/val.npz --positions 20000000 --puzzles-every 100000 --resident 12000000"

# Phase 2a: combined config vs baseline at 2M positions, 3 seeds (base s0/s1 come from Phase 1).
for s in 0 1 2; do run p2_best_s$s --seed $s $L2 $BEST; done
run p2_base_s2 --seed 2 $L2

# Phase 2b: do the gains hold at 20M positions?
run p2_base20 --seed 0 $L20
run p2_best20 --seed 0 $L20 $BEST

# Phase 3: training targets, all at 20M positions seen, BEST architecture.
# Wait for the ChessBench shards (prepared in parallel on the CPU box).
until [ $(ls data/cb/train_*.npz 2>/dev/null | wc -l) -ge 30 ] && [ -s data/cb/test_test.npz ]; do
  grep '^data/cb/' /root/map.txt | while read f u; do [ -s "$f" ] || curl -sf -o "$f" "$u"; done
  [ $(ls data/cb/train_*.npz 2>/dev/null | wc -l) -ge 30 ] && [ -s data/cb/test_test.npz ] || sleep 120
done
CB="data/cb/train_action_value-*.npz"
run p3_cb20     --seed 0 --train "$CB" $LV --positions 20000000 --puzzles-every 100000 --resident 12000000 $BEST
run p3_cbq20    --seed 0 --train "$CB" $LV --positions 20000000 --puzzles-every 100000 --resident 12000000 --q-weight 1 $BEST
run p3_mix20    --seed 0 --train "$CB" "data/lichess/train_00[0-9].npz" $LV --positions 20000000 --puzzles-every 100000 --resident 12000000 $BEST
