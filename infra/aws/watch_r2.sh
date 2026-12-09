cd /tmp/claude-0/s/825374009514/scratchpad
export AWS_ACCESS_KEY_ID=$GETKITE_AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY=$GETKITE_AWS_SECRET_ACCESS_KEY AWS_DEFAULT_REGION=us-east-1; B=s3://getkite-943436166711-us-east-1/pawn-experiments
CPU=${CPU:-i-04b4e7e7cd126c5ae}; GPU=${GPU:-i-06d4e79c862b3556a}
st() { aws ec2 describe-instances --instance-ids $1 --query 'Reservations[].Instances[].State.Name' --output text; }
while true; do
  c=$(st $CPU); g=$(st $GPU)
  log=$(aws s3 cp $B/phase6r2cpu/pawn.log - 2>/dev/null | grep -v '^+')
  if [ "$c" != running ] && [ "$c" != pending ] && ! echo "$log" | grep -q DAGGER_DONE; then
    n=$(TYPES="c7i.8xlarge c7a.8xlarge m7a.8xlarge m6a.8xlarge c6i.8xlarge m6i.8xlarge c6a.8xlarge" AMI=ami-0f3cf53976cd62294 bash aws/launch2.sh pawn-p6r2cpu aws/userdata_phase6r2cpu.sh 60 2>&1 | tail -1)
    echo "$(date -u +%H:%M) RELAUNCH cpu ($c): $n"; echo "$n" | grep -q '^i-' && CPU=$(echo $n | cut -d' ' -f1)
  fi
  rm -rf res/r2 && mkdir -p res/r2 && aws s3 cp $B/phase6r2/results.tgz - --quiet 2>/dev/null | tar xz -C res/r2 2>/dev/null
  if [ "$g" != running ] && [ "$g" != pending ]; then
    [ -e res/r2/out/cross_eval.json ] && { echo "$(date -u +%H:%M) R2_DONE"; break; }
    n=$(TYPES="g6.xlarge g5.xlarge g6.2xlarge g5.2xlarge g4dn.xlarge g6e.xlarge" bash aws/launch2.sh pawn-phase6r2 aws/userdata_phase6r2.sh 2>&1 | tail -1)
    echo "$(date -u +%H:%M) RELAUNCH gpu ($g): $n"; echo "$n" | grep -q '^i-' && GPU=$(echo $n | cut -d' ' -f1)
  fi
  t=$(ls -t res/r2/logs/ 2>/dev/null | head -1); l=$(tail -1 res/r2/logs/$t 2>/dev/null | cut -c1-90)
  d=$(aws s3 ls $B/data/dagger/ | awk '{print $4}' | grep -c '^r2_.*npz$')
  echo "$(date -u +%H:%M) cpu=$CPU:$c gpu=$GPU:$g r2_npz=$d | cpu: $(echo "$log" | grep -iE 'positions|wrote|Traceback|DONE' | tail -1 | cut -c1-80) | gpu $t: $l | $(ls res/r2/out 2>/dev/null | grep -E 'json$' | grep -v _ema | tr '\n' ' ')"
  sleep 300
done
