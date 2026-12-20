#!/bin/bash
# Launch one CPU box that plays protocol-v2 games for the given models and records its cost.
# TMPL=final_eval_cmds.tmpl.sh adds top-5 lookahead games and matches vs DeepMind 9M.
# TMPL=mcts_games_cmds.tmpl.sh takes entries name:sims[:cpuct:fpu:temp] (MCTS games, 1900-2800).
#   tools/v2_games.sh <batch> <experiment> <model> [model ...]
# HOURS sets the box's hard cap (default 3).
# Models are names under pawn-experiments/data/models/ (<name>.safetensors + <name>.json).
set -e
cd "$(dirname "$0")/.."
B=$1; EXP=$2; shift 2
export AWS_ACCESS_KEY_ID=$GETKITE_AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY=$GETKITE_AWS_SECRET_ACCESS_KEY AWS_DEFAULT_REGION=us-east-1 GETKITE_AWS_REGION=us-east-1
sed "s/__MODELS__/$*/" infra/aws/batches/${TMPL:-v2_games_cmds.tmpl.sh} > infra/aws/out/${B}_cmds.sh
files=""; for m in "$@"; do m=${m%%:*}; files="$files models/$m.safetensors models/$m.json"; done  # MCTS entries are name:sims
/home/user/venv/bin/python infra/aws/mkphase.py $B infra/aws/out/${B}_cmds.sh ${HOURS:-3} $files
out=$(TYPES="${TYPES:-c7i.8xlarge c7a.8xlarge c6i.8xlarge m7i.8xlarge}" bash infra/aws/launch2.sh pawn-$B infra/aws/out/userdata_$B.sh 40)
echo "$out"
/home/user/venv/bin/python infra/aws/cost.py add ${out%% *} $EXP "v2 games: $*"
