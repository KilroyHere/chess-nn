#!/bin/bash
# Package and launch the T4 teacher box (one L40S), recording it in the cost ledger.
set -e
cd "$(dirname "$0")/.."
export AWS_ACCESS_KEY_ID=$GETKITE_AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY=$GETKITE_AWS_SECRET_ACCESS_KEY AWS_DEFAULT_REGION=us-east-1 GETKITE_AWS_REGION=us-east-1
F="lichess/val.npz cb/test_test.npz"; P=""
for i in $(seq -w 0 125); do F="$F lichess/train_$(printf %03d $((10#$i))).npz"; P="$P lichess_t/train_$(printf %03d $((10#$i))).npz"; done
[ -n "$SKIP_PACKAGE" ] || PAWN_PUTS="$P" /home/user/venv/bin/python infra/aws/mkphase.py teacher infra/aws/batches/teacher_cmds.sh 20 $F
out=$(TYPES="${TYPES:-g6e.xlarge}" bash infra/aws/launch2.sh pawn-teacher infra/aws/out/userdata_teacher.sh 200 | tail -1); [[ $out == i-* ]] || { echo "launch failed"; exit 1; }
echo "$out"
/home/user/venv/bin/python infra/aws/cost.py add ${out%% *} t4_teacher "T4 teacher 3.99M, 254M positions + labels"
