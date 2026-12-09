#!/bin/bash
# Pawn Tier-1 ablations on one spot GPU. Fetched and run by the instance's user-data.
# Uploads logs/results to presigned S3 URLs every 2 minutes, then powers off (instance terminates).
# Env (set by user-data): CODE_URL, LOG_URL, RES_URL
exec > /var/log/pawn.log 2>&1
set -x
shutdown -h +240 "pawn hard cap"   # never run longer than 4 hours
W=/opt/pawnrun; mkdir -p $W/out $W/logs; cd $W

upload() {
  tar czf /tmp/res.tgz -C $W out logs 2>/dev/null
  curl -s -X PUT -T /tmp/res.tgz "$RES_URL" >/dev/null
  curl -s -X PUT -T /var/log/pawn.log "$LOG_URL" >/dev/null
}
( while true; do sleep 120; upload; done ) &
trap 'upload; shutdown -h now' EXIT

nvidia-smi
curl -sf "$CODE_URL" | tar xz -C $W || exit 1
PY=/opt/pytorch/bin/python
[ -x $PY ] || PY=python3
$PY -c "import torch,sys; print(sys.version, torch.__version__, torch.cuda.is_available())" || $PY -m pip install torch
$PY -m pip install -q python-chess numpy safetensors zstandard

# Data: puzzle set + first ~2.1M positions of the Lichess eval dump (val 100K, train 2M).
mkdir -p data
curl -sfL -o data/puzzles.csv https://storage.googleapis.com/searchless_chess/data/puzzles.csv || exit 1
curl -s https://database.lichess.org/lichess_db_eval.jsonl.zst \
  | $PY -c "
import sys, zstandard
r = zstandard.ZstdDecompressor().stream_reader(sys.stdin.buffer)
try:
    while (b := r.read(1 << 20)):
        sys.stdout.buffer.write(b)
except BrokenPipeError:
    pass
" | $PY prep.py --out data/evals --max 2000000 --puzzles data/puzzles.csv
ls -la data/evals
upload

run() {  # name seed args...
  local n=$1 s=$2; shift 2
  local A="--name ${n}_s$s --seed $s --train data/evals/train_*.npz --val data/evals/val.npz --positions 2000000 --out out"
  $PY -m pt.train $A "$@" > logs/${n}_s$s.txt 2>&1 || $PY -m pt.train $A --no-compile "$@" > logs/${n}_s$s.nocompile.txt 2>&1
  upload
}
for s in 0 1; do
  run base     $s
  run legal    $s --legal-mask
  run rel      $s --rel-bias
  run relgab8  $s --rel-bias --gab-templates 8
  run h8       $s --heads 8
  run mlp1     $s --mlp-mult 1 --dim 112
  run relonly  $s --rel-bias --no-gab --dim 104
done
echo ALL_DONE
