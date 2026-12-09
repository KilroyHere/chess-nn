export AWS_ACCESS_KEY_ID=$GETKITE_AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY=$GETKITE_AWS_SECRET_ACCESS_KEY AWS_DEFAULT_REGION=us-east-1; B=s3://getkite-943436166711-us-east-1/pawn-experiments
CPU=${CPU:-i-07a4bb5b6232bb70c}; GPU=i-023c04c60daaf83bc; SFB=i-06973c312b8dac016
while true; do
  c=$(aws ec2 describe-instances --instance-ids $CPU --query 'Reservations[].Instances[].State.Name' --output text)
  log=$(aws s3 cp $B/phase6r1cpu/pawn.log - 2>/dev/null | grep -v '^+')
  if [ "$c" != running ] && [ "$c" != pending ] && ! echo "$log" | grep -q DAGGER_DONE; then
    n=$(TYPES="c7i.8xlarge c7a.8xlarge m7a.8xlarge m6a.8xlarge c6i.8xlarge m6i.8xlarge c6a.8xlarge" AMI=ami-0f3cf53976cd62294 bash aws/launch2.sh pawn-p6r1cpu aws/userdata_phase6r1cpu.sh 60 2>&1 | tail -1)
    echo "$(date -u +%H:%M) RELAUNCH cpu ($c): $n"; echo "$n" | grep -q '^i-' && CPU=$(echo $n | cut -d' ' -f1)
  fi
  g=$(aws ec2 describe-instances --instance-ids $GPU $SFB --query 'Reservations[].Instances[].State.Name' --output text | tr '\t\n' '  ')
  d=$(aws s3 ls $B/data/dagger/ | awk '{print $4}' | tr '\n' ' ')
  echo "$(date -u +%H:%M) cpu=$c gpu,sf=[$g] | $(echo "$log" | grep -iE 'positions|wrote|skip|resumed|Traceback|DONE' | tail -1 | cut -c1-120) | s3: $d"
  echo "$d" | grep -q r1_003.npz && { echo R1_DATA; break; }
  sleep 240
done
