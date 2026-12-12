# Goal150 XI1 (sourced by gpu_box.sh, one L40S box): expert iteration pilot. L1 + 32-sim MCTS plays at
# ~2680 on our ladder (M1), against 2422 for the T4 teacher L1 learned from. Label 1M Lichess positions
# (250K from each of shards 100-103) with L1's own 32-sim search (root visit fractions, pt/mcts_label.py),
# and the same positions with T4's policy as the control; fine-tune L1 on each for 3M positions
# (3 passes, KD 0.8, P7's fine-tune schedule: LR x0.25, warmup 200, half decay), 2 seeds per arm.
# Success: xi >= xictl + 25 Elo (seed mean, protocol v2). Otherwise expert iteration is dropped.
BEST="--heads 8 --rel-bias --legal-mask --pad-heads"
FT="--muon-lr 0.005 --adam-lr 0.00075 --warmup 200 --decay-frac 0.5 --positions 3000000 --eval-every 1000 --puzzles-every 1000000 --resident 12000000"
A="--rel-graph keys --no-gab --layers 14 --dim 80 --kd-weight 0.8 --init data/models/l1_d14_ema --train data/xi/train_10[0-3].npz --val data/lichess/val.npz"
export PAWN_BATCH=xi1
# First attempt (2M positions, g6e.xlarge) labelled at 213 pos/s: Python-bound on 4 vCPUs, so the 3 h cap
# would have cut the fine-tunes. Halved, and one worker per vCPU.
$PY -m pt.mcts_label data/models/l1_d14_ema data/lichess/train_10[0-3].npz --sims 32 --n 250000 --trees 2048 \
  --workers $(nproc) --threads 1 --out-shards data/xi --out-teacher data/xi_t > logs/xi_label.txt 2>&1
upload
ls data/xi_t/train_10[0-3].npz | wc -l | grep -qx 4 || { echo "MCTS labels incomplete"; exit 1; }
$PY -m pt.teacher_label data/models/t4_ema data/xi/train_10[0-3].npz --out data/xi_t4 > logs/t4_label.txt 2>&1
for s in 0 1; do
  run xi_s$s --seed $s --teacher-dir data/xi_t $FT $BEST $A
  run xictl_s$s --seed $s --teacher-dir data/xi_t4 $FT $BEST $A
done
