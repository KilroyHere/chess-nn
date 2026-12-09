#!/bin/bash
# Data prep for phases 2-4 on a CPU spot box. Env: CODE_URL, LOG_URL, MAP_URL (file of "<name> <presigned PUT URL>").
exec > /var/log/pawn.log 2>&1
set -x
shutdown -h +300 "pawn prep hard cap"
W=/opt/prep; mkdir -p $W/lichess $W/cb $W/bags; cd $W
( while true; do sleep 60; curl -s -X PUT -T /var/log/pawn.log "$LOG_URL" >/dev/null; done ) &
trap 'curl -s -X PUT -T /var/log/pawn.log "$LOG_URL"; shutdown -h now' EXIT

apt-get update -q && apt-get install -y -q python3-venv python3-pip >/dev/null
python3 -m venv /opt/venv && PY=/opt/venv/bin/python
$PY -m pip install -q numpy python-chess zstandard
curl -sf "$CODE_URL" | tar xz -C $W || exit 1
curl -sf "$MAP_URL" -o /root/urls.txt || exit 1
curl -sfL -o puzzles.csv https://storage.googleapis.com/searchless_chess/data/puzzles.csv || exit 1

# Uploads finished shards (never *.tmp.npz) from a directory to "<prefix>/<name>" and deletes them.
uploader() {  # dir prefix
  while true; do
    for f in $1/*.npz; do
      [ -e "$f" ] || continue
      case "$f" in *.tmp.npz) continue ;; esac
      n=$2/$(basename $f)
      url=$(awk -v k="$n" '$1 == k {print $2}' /root/urls.txt)
      [ -z "$url" ] && { echo "no url for $n"; continue; }
      for t in 1 2 3 4; do curl -sf -X PUT -T "$f" "$url" && { echo "uploaded $n"; rm -f "$f"; break; }; sleep $((t * 10)); done
    done
    [ -e $1/.done ] && [ -z "$(ls $1/*.npz 2>/dev/null)" ] && break
    sleep 20
  done
}
uploader lichess lichess > /var/log/up_lichess.log 2>&1 &
UP1=$!
uploader cb cb > /var/log/up_cb.log 2>&1 &
UP2=$!

# ChessBench downloads (network) overlap with the Lichess prep (CPU).
(
  curl -sf -o bags/test.bag https://storage.googleapis.com/searchless_chess/data/test/action_value_data.bag
  for i in $(seq 0 34); do
    b=$(printf "action_value-%05d-of-02148_data.bag" $i)
    curl -sf -o bags/$b https://storage.googleapis.com/searchless_chess/data/train/$b || echo "download failed $b"
  done
  touch bags/.done
) &
DL=$!

curl -s https://database.lichess.org/lichess_db_eval.jsonl.zst | $PY -c "
import sys, zstandard
r = zstandard.ZstdDecompressor().stream_reader(sys.stdin.buffer)
while (b := r.read(1 << 22)):
    sys.stdout.buffer.write(b)
" | $PY prep.py --out lichess --max 1000000000 --puzzles puzzles.csv
touch lichess/.done
grep -c uploaded /var/log/up_lichess.log

wait $DL
ls bags | wc -l
$PY -m pt.prep_chessbench --out cb --puzzles puzzles.csv --prefix test --workers 1 bags/test.bag
$PY -m pt.prep_chessbench --out cb --puzzles puzzles.csv --prefix train --workers 10 bags/action_value-*.bag
touch cb/.done
wait $UP1 $UP2
cat /var/log/up_lichess.log /var/log/up_cb.log | grep -v "^uploaded" | head
echo "uploaded lichess $(grep -c uploaded /var/log/up_lichess.log) cb $(grep -c uploaded /var/log/up_cb.log)"
echo PREP_DONE
