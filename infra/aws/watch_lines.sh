cd /tmp/claude-0/s/825374009514/scratchpad
export AWS_ACCESS_KEY_ID=$GETKITE_AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY=$GETKITE_AWS_SECRET_ACCESS_KEY AWS_DEFAULT_REGION=us-east-1; B=s3://getkite-943436166711-us-east-1/pawn-experiments
GPU=${GPU:-i-0b78c6fb0dbdcacab}
while true; do
  g=$(aws ec2 describe-instances --instance-ids $GPU --query 'Reservations[].Instances[].State.Name' --output text)
  rm -rf res/lines && mkdir -p res/lines && aws s3 cp $B/lines/results.tgz - --quiet 2>/dev/null | tar xz -C res/lines 2>/dev/null
  nd=$(ls res/lines/out/*.done 2>/dev/null | wc -l)
  if [ "$nd" -ge 8 ]; then echo "$(date -u +%H:%M) LINES_DONE"; break; fi
  if [ "$g" != running ] && [ "$g" != pending ]; then
    n=$(TYPES="g6.xlarge g6.2xlarge g5.xlarge g5.2xlarge g4dn.xlarge g6e.xlarge" bash aws/launch2.sh pawn-lines aws/userdata_lines.sh 2>&1 | tail -1)
    echo "$(date -u +%H:%M) RELAUNCH gpu ($g, $nd done): $n"; echo "$n" | grep -q '^i-' && GPU=$(echo $n | cut -d' ' -f1)
  fi
  l=$(for f in res/lines/logs/lines_*.txt; do [ -e "$f" ] && echo "$(basename $f .txt): $(grep -E '^step' $f | tail -1 | cut -d' ' -f2,4,13-16)"; done | tr '\n' ';')
  echo "$(date -u +%H:%M) gpu=$GPU:$g done=$nd | prep: $(tail -2 res/lines/logs/prep.txt 2>/dev/null | head -1 | cut -c1-60) | $(cat res/lines/logs/data_compare.txt 2>/dev/null | tr '\n' ' ') | $l"
  sleep 240
done
