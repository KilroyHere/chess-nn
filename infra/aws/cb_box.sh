#!/bin/bash
# ChessBench-only conversion box. Env: CODE_URL, LOG_URL, MAP_URL (shared with the prep box).
exec > /var/log/pawn.log 2>&1
set -x
shutdown -h +90 "pawn cb hard cap"
W=/opt/prep; mkdir -p $W/cb $W/bags; cd $W
( while true; do sleep 60; curl -s -X PUT -T /var/log/pawn.log "$LOG_URL" >/dev/null; done ) &
trap 'curl -s -X PUT -T /var/log/pawn.log "$LOG_URL"; shutdown -h now' EXIT
apt-get update -q && apt-get install -y -q python3-venv >/dev/null
python3 -m venv /opt/venv && PY=/opt/venv/bin/python
$PY -m pip install -q numpy python-chess zstandard
curl -sf "$CODE_URL" | tar xz -C $W || exit 1
curl -sf "$MAP_URL" -o /root/urls.txt || exit 1
curl -sfL -o puzzles.csv https://storage.googleapis.com/searchless_chess/data/puzzles.csv || exit 1
curl -sf -o bags/test.bag https://storage.googleapis.com/searchless_chess/data/test/action_value_data.bag
seq 0 34 | xargs -P 8 -I{} sh -c 'b=$(printf "action_value-%05d-of-02148_data.bag" {}); curl -sf -o bags/$b https://storage.googleapis.com/searchless_chess/data/train/$b || echo "download failed $b"'
ls bags | wc -l
$PY -m pt.prep_chessbench --out cb --puzzles puzzles.csv --prefix test --workers 1 bags/test.bag
$PY -m pt.prep_chessbench --out cb --puzzles puzzles.csv --prefix train --workers 6 bags/action_value-*.bag
up() { url=$(awk -v k="cb/$(basename $1)" '$1 == k {print $2}' /root/urls.txt); curl -sf --retry 4 -X PUT -T "$1" "$url" && echo "uploaded $1"; }
export -f up
ls cb/*.npz | grep -v tmp | xargs -P 8 -I{} bash -c 'up {}'
echo CB_DONE
