#!/bin/bash
# Keep long student runs alive through spot interruptions: when a box ends before its run's .done
# marker is in its results.tgz, relaunch the same user data (the box restores results.tgz and pt.train
# resumes from its last checkpoint) and record the new box in the cost ledger. Prints one line per event.
#   tools/keep_students.sh <name>=<instance-id> [<name>=<instance-id> ...]
# State (current instance per run) is kept in $S/<name>.id, so a restarted keeper continues from it.
cd "$(dirname "$0")/.."
export AWS_ACCESS_KEY_ID=$GETKITE_AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY=$GETKITE_AWS_SECRET_ACCESS_KEY AWS_DEFAULT_REGION=us-east-1 GETKITE_AWS_REGION=us-east-1
B=s3://getkite-943436166711-us-east-1/pawn-experiments
S=/tmp/claude-0/s/825374009514/scratchpad/keep; mkdir -p $S
for a in "$@"; do n=${a%%=*}; [ -s $S/$n.id ] || echo ${a#*=} > $S/$n.id; done
while true; do
  live=0
  for a in "$@"; do
    n=${a%%=*}; i=$(cat $S/$n.id); [ -e $S/$n.finished ] && continue; live=1
    st=$(aws ec2 describe-instances --instance-ids $i --query 'Reservations[0].Instances[0].[State.Name,StateReason.Message]' --output text 2>/dev/null)
    case "$st" in terminated*) ;; *) continue;; esac
    mkdir -p $S/$n.res
    aws s3 cp --quiet $B/student_$n/results.tgz $S/$n.res/r.tgz && tar xzf $S/$n.res/r.tgz -C $S/$n.res out 2>/dev/null
    if [ -e $S/$n.res/out/$n.done ]; then echo "$n: finished ($i)"; touch $S/$n.finished; continue; fi
    k=$(( $(cat $S/$n.count 2>/dev/null || echo 0) + 1 )); echo $k > $S/$n.count
    if [ $k -gt 4 ]; then echo "$n: ended unfinished $k times; giving up (check its logs)"; touch $S/$n.finished; continue; fi
    echo "$n: $i ended before finishing ($st); relaunch $k"
    out=""
    for t in 1 2 3 4 5 6 7 8 9 10; do
      out=$(TYPES="g6e.xlarge" bash infra/aws/launch2.sh pawn-$n infra/aws/out/userdata_student_$n.sh 250 2>&1 | tail -1)
      [[ $out == i-* ]] && break; sleep 60
    done
    if [[ $out == i-* ]]; then
      echo ${out%% *} > $S/$n.id
      /home/user/venv/bin/python infra/aws/cost.py add ${out%% *} l1_student "$n: relaunch after spot interruption" >/dev/null
      echo "$n: relaunched as ${out%% *}"
    else
      echo "$n: relaunch failed ($out); will retry"
    fi
  done
  [ $live = 0 ] && { echo "all runs finished"; exit 0; }
  sleep 120
done
