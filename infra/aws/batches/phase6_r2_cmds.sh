# Phase 6 round 2 (sourced by gpu_box.sh): second DAgger iteration from the round-1 models, the
# Stockfish self-play arm (one round, from the Phase 4 model), then matches and a cross-evaluation table.
BEST="--heads 8 --rel-bias --legal-mask --pad-heads"
FT="--muon-lr 0.005 --adam-lr 0.00075 --warmup 200 --decay-frac 0.5 --positions 8000000 --eval-every 2000 --puzzles-every 1000000 --resident 12000000 --seed 0"
VAL="--val data/lichess/val.npz data/cb/test_test.npz data/dagger/r1_val.npz data/dagger/r2_val.npz"
fetch() {  # download any staged file from the map that is not here yet
  grep -E "^data/($1)" /root/map.txt | while read f u; do [ -s "$f" ] || { curl -sf -o "$f.part" "$u" && mv "$f.part" "$f"; }; done
}
have() { for f in "$@"; do [ -s $f ] || return 1; done; }
pick() {
  [ -e out/$1.pick ] || $PY -c "
import json
r = [json.loads(l) for l in open('out/$1.log.jsonl')][-1]
print('out/${1}_ema' if r['ema']['puzzles'] > r['puzzles'] else 'out/$1')" > out/$1.pick
}
match() {  # name weights: same harness and settings as Phase 4
  [ -e out/match_$1.json ] || { $PY -m pt.play $2 --levels 1600 1900 2200 --games 200 --avoid-repetition \
    --stockfish /opt/sf/stockfish --json out/match_$1.json > logs/match_$1.txt 2>&1; upload; }
}
if [ ! -x /opt/sf/stockfish ]; then
  mkdir -p /opt/sf/x && curl -sfL https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz | tar xz -C /opt/sf/x
  cp "$(find /opt/sf/x -type f -name 'stockfish-linux-x86-64-universal*' | head -1)" /opt/sf/stockfish && chmod +x /opt/sf/stockfish
fi

# Round-1 matches first: those models are staged before launch, so the GPU works while round 2 is labelled.
until have data/models/r1_dagger.safetensors data/models/r1_control.safetensors; do fetch models/; sleep 30; done
match p6_r1_dagger data/models/r1_dagger
match p6_r1_control data/models/r1_control

# Stockfish self-play arm (data due before round 2): same recipe as round-1 DAgger, with Stockfish's positions in place of the model's.
SF="data/dagger/sf_val.npz data/dagger/sf_000.npz data/dagger/sf_001.npz data/dagger/sf_002.npz data/dagger/sf_003.npz"
until have $SF; do fetch dagger/sf_; have $SF || sleep 120; done
run p6_sf --init data/models/p4_final --train "data/dagger/sf_0*.npz" data/lichess/train_090.npz --val data/lichess/val.npz data/cb/test_test.npz data/dagger/r1_val.npz data/dagger/sf_val.npz $FT $BEST
pick p6_sf; upload
match p6_sf "$(cat out/p6_sf.pick)"

# Round 2: rounds 1+2 relabelled positions (3.9M) + 4M unseen Lichess positions; control: 8M fresh Lichess.
R2="data/dagger/r2_val.npz data/dagger/r2_000.npz data/dagger/r2_001.npz data/dagger/r2_002.npz data/dagger/r2_003.npz"
until have $R2; do fetch dagger/r2_; have $R2 || sleep 120; done
run p6_r2_dagger --init data/models/r1_dagger --train "data/dagger/r1_0*.npz" "data/dagger/r2_0*.npz" "data/lichess/train_09[4-5].npz" $VAL $FT $BEST
run p6_r2_control --init data/models/r1_control --train "data/lichess/train_09[6-9].npz" $VAL $FT $BEST
pick p6_r2_dagger; pick p6_r2_control; upload

match p6_r2_dagger "$(cat out/p6_r2_dagger.pick)"
match p6_r2_control "$(cat out/p6_r2_control.pick)"

# Every model on every validation set: does each arm improve on its own distribution, and on the others?
[ -e out/cross_eval.json ] || $PY -c "
import json, torch, numpy as np
from pt.model import load
from pt.train import load_shards, batch, losses
models = {'p4_final': 'data/models/p4_final', 'r1_dagger': 'data/models/r1_dagger', 'r1_control': 'data/models/r1_control',
          'sf': open('out/p6_sf.pick').read().strip(), 'r2_dagger': open('out/p6_r2_dagger.pick').read().strip(),
          'r2_control': open('out/p6_r2_control.pick').read().strip()}
sets = ['data/lichess/val.npz', 'data/cb/test_test.npz', 'data/dagger/r1_val.npz', 'data/dagger/r2_val.npz', 'data/dagger/sf_val.npz']
data = {p: load_shards([p], 'cuda') for p in sets}
res = {}
for name, path in models.items():
    m = load(path, 'cuda'); res[name] = {}
    for p, d in data.items():
        n = len(d['value']); tot = np.zeros(4)
        with torch.no_grad():
            for i in range(0, n, 2048):
                idx = torch.arange(i, min(i + 2048, n), device='cuda')
                tot += np.array([float(x) for x in losses(m, *batch(d, idx))]) * len(idx)
        res[name][p] = dict(zip(('pol', 'value', 'acc', 'q'), (tot / n).tolist()))
    print(name, {p.split('/')[-1]: round(v['acc'], 4) for p, v in res[name].items()}, flush=True)
json.dump(res, open('out/cross_eval.json', 'w'))" > logs/cross_eval.txt 2>&1
upload
