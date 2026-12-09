#!/bin/bash
# Line data for the first N Lichess positions on a CPU spot box, uploaded to data/lichess_l/, then checked
# position-for-position against the Phase 2 shards in data/lichess/.
# Env: CODE_URL LOG_URL MAP_URL (lines "<put|get> <key> <presigned URL>") MAX
exec > /var/log/pawn.log 2>&1
set -x
shutdown -h +240 "pawn prep_lines hard cap"
W=/opt/prep; mkdir -p $W/lichess_l $W/old; cd $W
( while true; do sleep 60; curl -s -X PUT -T /var/log/pawn.log "$LOG_URL" >/dev/null; done ) & disown
trap 'curl -s -X PUT -T /var/log/pawn.log "$LOG_URL"; shutdown -h now' EXIT
apt-get update -q && apt-get install -y -q python3-venv >/dev/null
python3 -m venv /opt/venv && PY=/opt/venv/bin/python
$PY -m pip install -q numpy python-chess zstandard
curl -sf "$CODE_URL" | tar xz -C $W || exit 1
curl -sf "$MAP_URL" -o /root/urls.txt || exit 1
curl -sfL -o puzzles.csv https://storage.googleapis.com/searchless_chess/data/puzzles.csv || exit 1
url() { awk -v m="$1" -v k="$2" '$1 == m && $2 == k {print $3}' /root/urls.txt; }
nproc; df -h /

curl -s https://database.lichess.org/lichess_db_eval.jsonl.zst | $PY -c "
import sys, zstandard
r = zstandard.ZstdDecompressor().stream_reader(sys.stdin.buffer)
while (b := r.read(1 << 22)):
    sys.stdout.buffer.write(b)
" | $PY prep.py --out lichess_l --max ${MAX:-20000000} --puzzles puzzles.csv
ls -la lichess_l
N=$(ls lichess_l/train_*.npz 2>/dev/null | wc -l)
WANT=$(( ${MAX:-20000000} / 2000000 ))
[ -s lichess_l/val.npz ] && [ "$N" -ge "$WANT" ] || { echo "PREP_FAILED: $N train shards, want $WANT"; exit 1; }

# Same positions as data/lichess (Phase 2)? Then the old 20M numbers are comparable too.
for f in lichess_l/*.npz; do
  n=$(basename $f)
  curl -sf --retry 4 -o old/$n "$(url get lichess/$n)" || echo "download failed old/$n"
done
$PY -c "
import numpy as np, glob, os, sys
ok = True
for f in sorted(glob.glob('lichess_l/*.npz')):
    n = os.path.basename(f)
    try:
        a, b = np.load('old/' + n), np.load(f)
        same = len(a['value']) == len(b['value']) and all((a[k] == b[k]).all() for k in ['boards', 'aux', 'moves'])
        print(n, 'old', len(a['value']), 'new', len(b['value']), 'lines', b['lines'].shape, 'SAME' if same else 'DIFFERENT', flush=True)
        ok &= same
    except Exception as e:
        print(n, 'compare failed', e, flush=True); ok = False
print('ALL_SAME' if ok else 'NOT_ALL_SAME')
sys.exit(0 if ok else 1)
" || { echo PREP_FAILED: positions differ from data/lichess; exit 1; }
for f in lichess_l/*.npz; do
  n=lichess_l/$(basename $f)
  for t in 1 2 3 4; do curl -sf -X PUT -T "$f" "$(url put $n)" && { echo "uploaded $n"; break; }; sleep $((t * 10)); done
done
echo PREP_LINES_DONE
