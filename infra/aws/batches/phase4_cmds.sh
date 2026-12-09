# Phase 4: full training run + evaluation against the released Pawn under identical settings.
BEST="--heads 8 --rel-bias --legal-mask"
TRAIN="data/lichess/train_0[0-8][0-9].npz"
POSITIONS=180000000
VAL="--val data/lichess/val.npz data/cb/test_test.npz"

# Stockfish 19 (the version the README's matches used)
if [ ! -x /opt/sf/stockfish ]; then
  mkdir -p /opt/sf/x && curl -sfL https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz | tar xz -C /opt/sf/x
  cp "$(find /opt/sf/x -type f -name 'stockfish-linux-x86-64-universal*' | head -1)" /opt/sf/stockfish && chmod +x /opt/sf/stockfish
fi
/opt/sf/stockfish <<< "quit" | head -1

# Head-dim padding is numerically identical; use it only if it is measurably faster on this GPU.
[ -s logs/bench.txt ] || $PY -m pt.bench --heads 8 --rel-bias > logs/bench.txt 2>&1
cat logs/bench.txt
PADF=$($PY -c "
import json
r = {d['pad_heads']: d['pos_per_s'] for d in map(json.loads, [l for l in open('logs/bench.txt') if l.startswith('{')])}
print('--pad-heads' if r.get(True, 0) > 1.05 * r.get(False, 0) else '')" 2>/dev/null)
echo "pad flag: '$PADF'"

run p4_full --seed 0 --train "$TRAIN" $VAL --positions $POSITIONS --eval-every 10000 --puzzles-every 50000 \
  --resident 16000000 --ckpt-every 2000 $BEST $PADF

# Pick raw or EMA weights by full puzzle accuracy (both are scored at the end of the run).
WSEL=$($PY -c "
import json
r = [json.loads(l) for l in open('out/p4_full.log.jsonl')][-1]
print('out/p4_full_ema' if r['ema']['puzzles'] > r['puzzles'] else 'out/p4_full')")
echo "final weights: $WSEL"
cp $WSEL.safetensors out/final.safetensors && cp $WSEL.json out/final.json
upload

# Matches: released Pawn vs new model, same harness and settings as results/matches.md.
for m in released final; do
  [ -e out/match_$m.json ] && continue
  ck=out/final; [ $m = released ] && ck=weights/pawn-1m
  $PY -m pt.play $ck --levels 1600 1900 2200 --games 200 --avoid-repetition --stockfish /opt/sf/stockfish \
    --json out/match_$m.json > logs/match_$m.txt 2>&1
  upload
done
# Puzzle score of the released weights through the same PyTorch evaluator.
$PY -c "
from pt.model import load; from pt.engine import Engine, puzzle_accuracy; import json, torch
d = 'cuda' if torch.cuda.is_available() else 'cpu'
json.dump(puzzle_accuracy(Engine(load('weights/pawn-1m', d)), 'data/puzzles.csv'), open('out/puzzles_released.json', 'w'))"
