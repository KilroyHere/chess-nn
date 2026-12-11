#!/bin/bash
# usage: tools/watch_box.sh <s3-prefix> <instance-id> [extra-regex]: prints notable new log lines and state changes
export AWS_ACCESS_KEY_ID="$GETKITE_AWS_ACCESS_KEY_ID" AWS_SECRET_ACCESS_KEY="$GETKITE_AWS_SECRET_ACCESS_KEY" AWS_DEFAULT_REGION=us-east-1
P=$1; I=$2; X=${3:-zzzz}; seen=0; last=""; T=/tmp/claude-0/s/825374009514/scratchpad/aws; mkdir -p $T
while true; do
  st=$(aws ec2 describe-instances --instance-ids $I --query 'Reservations[0].Instances[0].State.Name' --output text 2>/dev/null)
  [ "$st" != "$last" ] && echo "instance $I: $st" && last=$st
  if aws s3 cp s3://getkite-943436166711-us-east-1/pawn-experiments/$P/pawn.log $T/$P.log --quiet 2>/dev/null; then
    n=$(wc -l < $T/$P.log)
    if [ $n -gt $seen ]; then
      tail -n +$((seen+1)) $T/$P.log | grep -E "vs SF|estimated Elo|done:|Error|Traceback|Killed|^download failed|ALL_DONE|missing model|^\+ \\\$PY -m pt|$X" | grep -v "^+ curl" | cut -c1-220
      seen=$n
    fi
  fi
  [ "$st" = "terminated" ] && echo "instance terminated" && exit 0
  sleep 60
done
