#!/bin/bash
# Generic GPU runner. Env: CODE_URL CMDS_URL MAP_URL LOG_URL RES_URL RES_GET_URL HOURS PAWN_BATCH PAWN_PART PAWN_COMMIT
#   MAP_URL: file of "<relative path> <presigned GET URL>" lines, downloaded into $W/<path>
#   RES_GET_URL: previous results.tgz (restored so interrupted runs resume from their checkpoints)
exec > /var/log/pawn.log 2>&1
set -x
shutdown -h +$((${HOURS:-4} * 60)) "pawn hard cap"
W=/opt/pawnrun; mkdir -p $W/out $W/logs; cd $W
# upload() names the run directory literally: a sourced cmds.sh may reuse $W.
upload() {
  tar czf /tmp/res.tgz -C /opt/pawnrun out logs 2>/dev/null
  curl -s -X PUT -T /tmp/res.tgz "$RES_URL" >/dev/null
  curl -s -X PUT -T /var/log/pawn.log "$LOG_URL" >/dev/null
}
( while true; do sleep 120; upload; done ) & disown  # disowned so a bare `wait` in cmds.sh does not wait on it
trap 'upload; shutdown -h now' EXIT

nvidia-smi
# Recorded in each run's <name>.run.json (see pt/runrecord.py).
TOK=$(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60")
export PAWN_INSTANCE_TYPE=$(curl -s -m 2 -H "X-aws-ec2-metadata-token: $TOK" http://169.254.169.254/latest/meta-data/instance-type)
export PAWN_BATCH PAWN_PART PAWN_COMMIT
curl -sf "$CODE_URL" | tar xz -C $W || exit 1
curl -sf "$RES_GET_URL" -o /tmp/prev.tgz && tar xzf /tmp/prev.tgz -C $W && echo "restored previous results"
PY=/opt/pytorch/bin/python
[ -x $PY ] || PY=python3
$PY -m pip install -q python-chess numpy safetensors zstandard
mkdir -p data
curl -sfL -o data/puzzles.csv https://storage.googleapis.com/searchless_chess/data/puzzles.csv || exit 1
if [ -n "$MAP_URL" ]; then
  curl -sf "$MAP_URL" -o /root/map.txt || exit 1
  awk '{print $1}' /root/map.txt | xargs -n1 dirname | sort -u | xargs -I{} mkdir -p {}
  # 8 parallel downloads, 4 retries each
  xargs -P 8 -L 1 sh -c '[ -s "$0" ] || curl -sf --retry 4 -o "$0" "$1" || echo "download failed $0"' < /root/map.txt
  du -sh data/*
fi
upload

run() {  # name args...  (finished runs are skipped, so a restarted box resumes where it left off)
  local n=$1; shift
  [ -e out/$n.done ] && return
  $PY -m pt.train --name $n --out out "$@" > logs/$n.txt 2>&1 || $PY -m pt.train --name $n --out out --no-compile "$@" >> logs/$n.txt 2>&1
  grep -q '"ema": {' out/$n.log.jsonl 2>/dev/null && touch out/$n.done
  upload
}
# putf <local file> <name under data/>: upload a data file through its presigned PUT (PAWN_PUTS in mkphase.py)
[ -n "$PUTS_URL" ] && curl -sf "$PUTS_URL" -o /root/puts.txt
putf() { local u=$(awk -v k="$2" '$1 == k {print $2}' /root/puts.txt); [ -n "$u" ] && curl -sf --retry 4 -X PUT -T "$1" "$u" && echo "put $2"; }
curl -sf "$CMDS_URL" -o /root/cmds.sh || exit 1
source /root/cmds.sh
upload
echo ALL_DONE
