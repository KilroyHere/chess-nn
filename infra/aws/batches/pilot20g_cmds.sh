# Goal150 pilot P7 (sourced by gpu_box.sh, one box): on-policy distillation. P6 showed a stronger teacher
# improves the 20M student's policy loss to keys180's level (1.449 vs 1.452) but not its play (2240 vs
# 2279): KD teaches the teacher's judgement on Lichess positions only. Hypothesis: the gap is in
# positions the model reaches itself. Fine-tune the P6 students (d14t4) for 8M positions with T4 KD 0.8,
# Phase 6's fine-tune schedule (LR x0.25, warmup 200, half decay):
#   ft_ctl: Lichess shards 100-103 (unseen, 8M)
#   ft_dag: model-game positions (k1_000-005 from keys180's games, r2_000-001 from Phase 6 r1's games;
#           Stockfish 75K-node labels, 4M) + Lichess 100-101 (4M): ~50/50
# Success: ft_dag >= ft_ctl + 25 Elo (seed mean). Then the long run ends with this stage.
BEST="--heads 8 --rel-bias --legal-mask --pad-heads"
FT="--muon-lr 0.005 --adam-lr 0.00075 --warmup 200 --decay-frac 0.5 --positions 8000000 --eval-every 2000 --puzzles-every 1000000 --resident 12000000"
A="--rel-graph keys --no-gab --layers 14 --dim 80 --teacher data/models/t4_ema --kd-weight 0.8"
VAL="--val data/lichess/val.npz data/dagger/k1_val.npz data/dagger/r2_val.npz"
export PAWN_BATCH=pilot20g
for s in 0 1; do
  run ftdag_s$s --seed $s --init data/models/d14t4_s${s}_ema --train data/dagger/k1_00[0-5].npz data/dagger/r2_00[01].npz data/lichess/train_10[01].npz $VAL $FT $BEST $A
  run ftctl_s$s --seed $s --init data/models/d14t4_s${s}_ema --train data/lichess/train_10[0-3].npz $VAL $FT $BEST $A
done
