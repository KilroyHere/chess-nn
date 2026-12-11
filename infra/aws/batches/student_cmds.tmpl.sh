# Goal150 L1: the long student run (sourced by gpu_box.sh on one L40S box). Architecture and KD weight are
# chosen by pilots P1/P2 and filled in by tools/launch_student.sh:
#   __NAME__  run name        __ARCH__  architecture flags        __KDW__  KD weight
#   __POS__   positions seen (one pass over the data is 254,517,883)
# Data: all 126 Lichess shards; half (or __KDW__) of each policy target from the T4 teacher's precomputed
# policy (data/lichess_t, pt/teacher_label.py), so the student trains at full speed.
BEST="--heads 8 --rel-bias --legal-mask --pad-heads"
export PAWN_BATCH=student
run __NAME__ --seed 0 --train data/lichess/train_*.npz --val data/lichess/val.npz data/cb/test_test.npz --positions __POS__ \
  --eval-every 20000 --puzzles-every 100000 --resident 16000000 --ckpt-every 2000 $BEST __ARCH__ \
  --teacher-dir data/lichess_t --kd-weight __KDW__
