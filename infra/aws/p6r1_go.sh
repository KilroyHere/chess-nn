# Stage Phase 4 final weights and launch the Phase 6 round-1 CPU box (DAgger generation + labelling).
set -e
cd /tmp/claude-0/s/825374009514/scratchpad
export AWS_ACCESS_KEY_ID=$GETKITE_AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY=$GETKITE_AWS_SECRET_ACCESS_KEY AWS_DEFAULT_REGION=us-east-1
B=s3://getkite-943436166711-us-east-1/pawn-experiments
mkdir -p models && cp res/p4/out/final.safetensors models/p4_final.safetensors && cp res/p4/out/final.json models/p4_final.json
aws s3 cp models/p4_final.safetensors $B/data/models/p4_final.safetensors --quiet
aws s3 cp models/p4_final.json $B/data/models/p4_final.json --quiet
venv/bin/python aws/mkdagger.py phase6r1cpu r1 models/p4_final 2000000 75000 3
TYPES="c7a.8xlarge c6a.8xlarge c7i.8xlarge" AMI=ami-0f3cf53976cd62294 bash aws/launch2.sh pawn-p6r1cpu aws/userdata_phase6r1cpu.sh 60
