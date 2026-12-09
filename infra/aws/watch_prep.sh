#!/bin/bash
# usage: watch.sh <phase-prefix> <instance-id>; prints new notable log lines from S3 + instance state changes
export AWS_ACCESS_KEY_ID="$GETKITE_AWS_ACCESS_KEY_ID" AWS_SECRET_ACCESS_KEY="$GETKITE_AWS_SECRET_ACCESS_KEY" AWS_DEFAULT_REGION="$GETKITE_AWS_REGION"
P=$1; I=$2; seen=0; last_state=""
while true; do
  st=$(aws ec2 describe-instances --instance-ids $I --query 'Reservations[0].Instances[0].State.Name' --output text 2>/dev/null)
  [ "$st" != "$last_state" ] && echo "instance $I: $st" && last_state=$st
  if aws s3 cp s3://getkite-943436166711-us-east-1/pawn-experiments/$P/pawn.log /tmp/claude-0/s/825374009514/scratchpad/aws/$P.log --quiet 2>/dev/null; then
    n=$(wc -l < /tmp/claude-0/s/825374009514/scratchpad/aws/$P.log)
    if [ $n -gt $seen ]; then
      tail -n +$((seen+1)) /tmp/claude-0/s/825374009514/scratchpad/aws/$P.log | grep -E "PREP_DONE|uploaded lichess|^[0-9]+$|wrote val|done:|Error|error|Traceback|Killed|No such|ALL_DONE|True$|False$|^\+ run |^\+ \$PY -m pt.train" | grep -v "^+ curl" | cut -c1-200
      seen=$n
    fi
  fi
  [ "$st" = "terminated" ] && echo "instance terminated" && exit 0
  sleep 60
done
