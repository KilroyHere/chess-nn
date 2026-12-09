# Phase 6 round 1 (sourced by gpu_box.sh): fine-tune the Phase 4 model on its own positions
# relabelled by Stockfish (DAgger), against a control fine-tuned on the same amount of fresh Lichess data.
BEST="--heads 8 --rel-bias --legal-mask --pad-heads"
FT="--muon-lr 0.005 --adam-lr 0.00075 --warmup 200 --decay-frac 0.5 --positions 8000000 --eval-every 2000 --puzzles-every 1000000 --resident 12000000 --seed 0"
VAL="--val data/lichess/val.npz data/cb/test_test.npz data/dagger/r1_val.npz"

# Stockfish 19 for the Phase 4 matches.
if [ ! -x /opt/sf/stockfish ]; then
  mkdir -p /opt/sf/x && curl -sfL https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz | tar xz -C /opt/sf/x
  cp "$(find /opt/sf/x -type f -name 'stockfish-linux-x86-64-universal*' | head -1)" /opt/sf/stockfish && chmod +x /opt/sf/stockfish
fi
# Phase 4 matches, re-run here (the Phase 4 box finished them, but its final upload was lost).
until [ -s data/models/p4_final.safetensors ] && [ -s data/models/p4_final.json ]; do
  grep -E '^data/models/' /root/map.txt | while read f u; do [ -s "$f" ] || { curl -sf -o "$f.part" "$u" && mv "$f.part" "$f"; }; done; sleep 30
done
[ -e out/match_p4_final.json ] || { $PY -m pt.play data/models/p4_final --levels 1600 1900 2200 --games 200 --avoid-repetition \
  --stockfish /opt/sf/stockfish --json out/match_p4_final.json > logs/match_p4_final.txt 2>&1; upload; }

# While the CPU box generates and labels round-1 positions: re-run Phase 3's
# Lichess + ChessBench action-value mix (its first attempt was lost to a spot interruption at 81%), now with checkpoints.
run p3_avmix40 --train "data/lichess/train_00[0-9].npz" "data/cbav/av_*.npz" --positions 40000000 --q-weight 1 --seed 0 \
  --val data/lichess/val.npz data/cb/test_test.npz --puzzles-every 100000 --resident 12000000 --ckpt-every 2000 --heads 8 --rel-bias --legal-mask --pad-heads

# The relabelled shards are staged while the runs above train: wait for them.
need() { for f in data/models/p4_final.safetensors data/models/p4_final.json data/dagger/r1_val.npz data/dagger/r1_000.npz data/dagger/r1_001.npz data/dagger/r1_002.npz data/dagger/r1_003.npz; do [ -s $f ] || return 1; done; }
until need; do
  grep -E '^data/(dagger|models)/' /root/map.txt | while read f u; do [ -s "$f" ] || { curl -sf -o "$f.part" "$u" && mv "$f.part" "$f"; }; done
  need || sleep 120
done
# DAgger: 1.95M relabelled on-policy positions + 2M Lichess positions the Phase 4 run never saw (~50/50), ~2 epochs.
run p6_r1_dagger --init data/models/p4_final --train "data/dagger/r1_0*.npz" data/lichess/train_090.npz $VAL $FT $BEST
# Control: 8M fresh Lichess positions, same steps and schedule.
run p6_r1_control --init data/models/p4_final --train "data/lichess/train_09[0-3].npz" $VAL $FT $BEST
# Also score the starting model on the same validation sets (0 training steps is not supported, so evaluate directly).
[ -e out/p4_final_eval.json ] || $PY -c "
import json, torch, numpy as np
from pt.model import load
from pt.train import load_shards, batch, losses
m = load('data/models/p4_final', 'cuda')
res = {}
for p in ['data/lichess/val.npz', 'data/cb/test_test.npz', 'data/dagger/r1_val.npz']:
    d = load_shards([p], 'cuda'); n = len(d['value']); tot = np.zeros(4)
    with torch.no_grad():
        for i in range(0, n, 2048):
            idx = torch.arange(i, min(i + 2048, n), device='cuda')
            tot += np.array([float(x) for x in losses(m, *batch(d, idx))]) * len(idx)
    res[p] = dict(zip(('pol', 'value', 'acc', 'q'), (tot / n).tolist()))
json.dump(res, open('out/p4_final_eval.json', 'w')); print(res)"
for n in p6_r1_dagger p6_r1_control; do
  [ -e out/$n.pick ] || $PY -c "
import json
r = [json.loads(l) for l in open('out/$n.log.jsonl')][-1]
print('out/${n}_ema' if r['ema']['puzzles'] > r['puzzles'] else 'out/$n')" > out/$n.pick
done
upload
