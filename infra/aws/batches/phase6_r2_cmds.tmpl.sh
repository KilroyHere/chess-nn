# Phase 6 round 2: second DAgger iteration from the round-1 models, then the full match evaluation.
BEST="--heads 8 --rel-bias --legal-mask __PADF__"
FT="--muon-lr 0.005 --adam-lr 0.00075 --warmup 200 --decay-frac 0.5 --positions 8000000 --eval-every 2000 --puzzles-every 1000000 --resident 12000000 --seed 0"
VAL="--val data/lichess/val.npz data/cb/test_test.npz data/dagger/r1_val.npz data/dagger/r2_val.npz"
# DAgger: rounds 1+2 relabelled positions (3.9M) + 4M unseen Lichess positions.
run p6_r2_dagger --init data/models/r1_dagger --train "data/dagger/r1_0*.npz" "data/dagger/r2_0*.npz" "data/lichess/train_09[4-5].npz" $VAL $FT $BEST
run p6_r2_control --init data/models/r1_control --train "data/lichess/train_09[6-9].npz" $VAL $FT $BEST
for n in p6_r2_dagger p6_r2_control; do
  [ -e out/$n.pick ] || $PY -c "
import json
r = [json.loads(l) for l in open('out/$n.log.jsonl')][-1]
print('out/${n}_ema' if r['ema']['puzzles'] > r['puzzles'] else 'out/$n')" > out/$n.pick
done
upload
if [ ! -x /opt/sf/stockfish ]; then
  mkdir -p /opt/sf/x && curl -sfL https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz | tar xz -C /opt/sf/x
  cp "$(find /opt/sf/x -type f -name 'stockfish-linux-x86-64-universal*' | head -1)" /opt/sf/stockfish && chmod +x /opt/sf/stockfish
fi
# Same match harness and settings as Phase 4 (released model and Phase 4 final were matched there).
for n in p6_r2_dagger p6_r2_control; do
  [ -e out/match_$n.json ] && continue
  $PY -m pt.play $(cat out/$n.pick) --levels 1600 1900 2200 --games 200 --avoid-repetition --stockfish /opt/sf/stockfish \
    --json out/match_$n.json > logs/match_$n.txt 2>&1
  upload
done
