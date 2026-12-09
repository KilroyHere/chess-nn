# Stage round-1 models from the r1 GPU results and launch the round-2 CPU box; package the round-2 GPU job.
set -e
cd /tmp/claude-0/s/825374009514/scratchpad
export AWS_ACCESS_KEY_ID=$GETKITE_AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY=$GETKITE_AWS_SECRET_ACCESS_KEY AWS_DEFAULT_REGION=us-east-1
B=s3://getkite-943436166711-us-east-1/pawn-experiments
rm -rf res/r1 && mkdir -p res/r1 && aws s3 cp $B/phase6r1/results.tgz - --quiet | tar xz -C res/r1
for n in dagger control; do
  w=$(cat res/r1/out/p6_r1_$n.pick); echo "r1_$n <- $w"
  cp res/r1/$w.safetensors models/r1_$n.safetensors; cp res/r1/$w.json models/r1_$n.json
  aws s3 cp models/r1_$n.safetensors $B/data/models/r1_$n.safetensors --quiet
  aws s3 cp models/r1_$n.json $B/data/models/r1_$n.json --quiet
done
venv/bin/python aws/mkdagger.py phase6r2cpu r2 models/r1_dagger 2000000 75000 4
D="lichess/val.npz cb/test_test.npz lichess/train_090.npz"
for i in 4 5 6 7 8 9; do D="$D lichess/train_09$i.npz"; done
for p in r1 r2 sf; do D="$D dagger/${p}_val.npz"; for i in 0 1 2 3; do D="$D dagger/${p}_00$i.npz"; done; done
for m in p4_final r1_dagger r1_control; do D="$D models/$m.safetensors models/$m.json"; done
venv/bin/python aws/mkphase.py phase6r2 aws/phase6_r2_cmds.sh 6 $D
TYPES="c7i.8xlarge c7a.8xlarge m7a.8xlarge m6a.8xlarge c6i.8xlarge m6i.8xlarge c6a.8xlarge" AMI=ami-0f3cf53976cd62294 bash aws/launch2.sh pawn-p6r2cpu aws/userdata_phase6r2cpu.sh 60
