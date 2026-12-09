# Best-line test (sourced by gpu_box.sh): re-prepare the first 2.1M Lichess positions with each multi-PV
# line's first 4 moves, then 4 arms x 2 seeds at 2M positions, two runs at a time on the one GPU.
BEST="--heads 8 --rel-bias --legal-mask --pad-heads"
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); MEM=${MEM:-0}
D=data/lichess_l
L2="--train $D/train_000.npz --val $D/val.npz --positions 2000000"
if [ ! -s $D/train_000.npz ]; then
  mkdir -p $D
  curl -s https://database.lichess.org/lichess_db_eval.jsonl.zst | $PY -c "
import sys, zstandard
r = zstandard.ZstdDecompressor().stream_reader(sys.stdin.buffer)
while (b := r.read(1 << 22)):
    sys.stdout.buffer.write(b)
" | $PY prep.py --out $D --max 2000000 --puzzles data/puzzles.csv > logs/prep.txt 2>&1
  ls -la $D >> logs/prep.txt
fi
# Same positions as the Phase 2 data? (Then the old baseline numbers are directly comparable too.)
$PY -c "
import numpy as np
for n in ['val.npz', 'train_000.npz']:
    try:
        a, b = np.load('data/lichess/' + n), np.load('$D/' + n)
        same = len(a['value']) == len(b['value']) and all((a[k] == b[k]).all() for k in ['boards', 'aux', 'moves'])
        print(n, 'old', len(a['value']), 'new', len(b['value']), 'SAME' if same else 'DIFFERENT')
    except Exception as e:
        print(n, 'compare failed', e)
" > logs/data_compare.txt 2>&1
upload
for s in 0 1; do
  # Wait on these two PIDs only: a bare `wait` also waits on gpu_box.sh's endless upload loop and hangs.
  run lines_base_s$s --seed $s $L2 $BEST & a=$!
  run lines_heads2_s$s --seed $s $L2 $BEST --line-mode heads --line-len 2 & b=$!
  wait $a $b
  # Two ar runs need >16 GB together (a T4 ran out of memory), so run them one at a time on smaller GPUs.
  run lines_ar2_s$s --seed $s $L2 $BEST --line-mode ar --line-len 2 --line-pvs 5 & a=$!
  [ "$MEM" -ge 20000 ] || { wait $a; a=; }
  run lines_ar3_s$s --seed $s $L2 $BEST --line-mode ar --line-len 3 --line-pvs 5 & b=$!
  wait $a $b
done
# Speed check: the 8 runs above shared GPUs and GPU types (L4/T4/...), so their pos/s are not comparable.
# Each arm alone, same GPU, 600 steps; read the rate between steps 200 and 600 from logs/speed_<arm>.txt.
if [ ! -e out/speed.done ]; then
  S="--seed 0 $L2 $BEST --positions 615000"; mkdir -p speed
  for a in "base:" "heads2:--line-mode heads --line-len 2" "ar2:--line-mode ar --line-len 2 --line-pvs 5" \
           "ar3:--line-mode ar --line-len 3 --line-pvs 5"; do
    $PY -m pt.train --name speed_${a%%:*} $S --out speed ${a#*:} > logs/speed_${a%%:*}.txt 2>&1
  done
  nvidia-smi --query-gpu=name,memory.total --format=csv > logs/speed_gpu.txt
  touch out/speed.done
  upload
fi
