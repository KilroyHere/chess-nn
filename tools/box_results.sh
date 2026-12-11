#!/bin/bash
# usage: tools/box_results.sh <s3-prefix> [glob]: fetch a box's results.tgz and print its logs matching glob
export AWS_ACCESS_KEY_ID="$GETKITE_AWS_ACCESS_KEY_ID" AWS_SECRET_ACCESS_KEY="$GETKITE_AWS_SECRET_ACCESS_KEY" AWS_DEFAULT_REGION=us-east-1
T=/tmp/claude-0/s/825374009514/scratchpad/res/$1; mkdir -p $T
aws s3 cp --quiet s3://getkite-943436166711-us-east-1/pawn-experiments/$1/results.tgz $T/r.tgz && tar xzf $T/r.tgz -C $T
for f in $T/logs/${2:-*}; do echo "== $(basename $f)"; grep -E "vs SF|estimated|Error|Traceback|step [0-9]+0000/|done|puzzles" $f | tail -6 | cut -c1-200; done
