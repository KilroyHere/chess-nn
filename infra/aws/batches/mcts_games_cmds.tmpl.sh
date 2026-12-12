# MCTS game test (sourced by gpu_box.sh on a CPU box), reported separately from the one-pass headline:
# pt.play --mcts N vs Stockfish 19 at UCI_Elo 1900/2200/2500/2800, 150 book openings x both colours, 50 ms/move.
# The four levels run as parallel processes, each pinned (taskset) to its own quarter of the CPUs, so the
# Stockfish pool of each process is sized to its own CPUs and Stockfish never gets less than its 50 ms.
# MODELS holds entries name:sims[:cpuct:fpu:temp], filled in by tools/v2_games.sh.
MODELS="__MODELS__"
if [ ! -x /opt/sf/stockfish ]; then
  mkdir -p /opt/sf/x && curl -sfL https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz | tar xz -C /opt/sf/x
  cp "$(find /opt/sf/x -type f -name 'stockfish-linux-x86-64-universal*' | head -1)" /opt/sf/stockfish && chmod +x /opt/sf/stockfish
fi
nproc; lscpu | grep 'Model name'
NC=$(nproc); Q=$((NC / 4))
for spec in $MODELS; do
  IFS=: read n sims c fpu temp <<< "$spec"; c=${c:-2.0}; fpu=${fpu:-0.3}; temp=${temp:-1.0}
  t=mcts_${n}_s$sims
  [ -e out/$t.json ] && continue
  k=0
  for lv in 1900 2200 2500 2800; do
    [ -e out/${t}_$lv.json ] || OMP_NUM_THREADS=$Q taskset -c $((k * Q))-$((k * Q + Q - 1)) \
      $PY -m pt.play data/models/$n --levels $lv --book pt/openings_v2.epd --mcts $sims --cpuct $c --fpu $fpu \
      --policy-temp $temp --stockfish /opt/sf/stockfish --json out/${t}_$lv.json --pgn out/${t}_$lv.pgn > logs/${t}_$lv.txt 2>&1 &
    k=$((k + 1))
  done
  wait
  $PY - "$t" <<'PYEOF'
import json, sys
from pt.play import mle_elo
t = sys.argv[1]; rows = []
for lv in (1900, 2200, 2500, 2800):
    d = json.load(open(f"out/{t}_{lv}.json")); rows += d["levels"]
elo, lo, hi = mle_elo([(r["level"], r["score"], r["w"] + r["d"] + r["l"]) for r in rows], ci=True)
json.dump({**{k: d[k] for k in ("checkpoint", "mcts", "book", "movetime")}, "levels": rows, "elo": elo, "elo_ci": [lo, hi]},
          open(f"out/{t}.json", "w"))
print(t, elo, lo, hi)
PYEOF
  upload
done
