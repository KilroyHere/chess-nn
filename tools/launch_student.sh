#!/bin/bash
# Package and launch one long student run (one L40S box), recording it in the cost ledger.
#   tools/launch_student.sh <name> <kd-weight> <positions> <arch flags...>
# e.g. tools/launch_student.sh l1_deep14 0.8 508000000 --rel-graph keys --no-gab --layers 14 --dim 80
# Env: RATE (expected positions/s, sizes the box's time cap), EXP (cost-ledger experiment name), TYPES.
set -e
cd "$(dirname "$0")/.."
N=$1; W=$2; P=$3; shift 3; A="$*"
export AWS_ACCESS_KEY_ID=$GETKITE_AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY=$GETKITE_AWS_SECRET_ACCESS_KEY AWS_DEFAULT_REGION=us-east-1 GETKITE_AWS_REGION=us-east-1
sed "s/__NAME__/$N/; s/__KDW__/$W/; s/__POS__/$P/; s/__ARCH__/$A/" infra/aws/batches/student_cmds.tmpl.sh > infra/aws/out/student_$N.sh
F="lichess/val.npz cb/test_test.npz"
for i in $(seq 0 125); do s=$(printf %03d $i); F="$F lichess/train_$s.npz lichess_t/train_$s.npz"; done
hours=$(( P / ${RATE:-18000} / 3600 * 13 / 10 + 3 ))  # RATE: expected positions/s (1M student: 18000)
/home/user/venv/bin/python infra/aws/mkphase.py student_$N infra/aws/out/student_$N.sh $hours $F
out=$(TYPES="${TYPES:-g6e.xlarge}" bash infra/aws/launch2.sh pawn-$N infra/aws/out/userdata_student_$N.sh 250 | tail -1); [[ $out == i-* ]] || { echo "launch failed"; exit 1; }
echo "$out"
/home/user/venv/bin/python infra/aws/cost.py add ${out%% *} ${EXP:-l1_student} "$N: KD $W, $P positions, $A"
