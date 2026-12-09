# recur20/ray20 game test (sourced by gpu_box.sh on a CPU box). PAWN_PART=s<seed>: that seed's EMA models
# vs Stockfish 19 at UCI_Elo 1600/1900/2200, 200 games per level. Same harness and flags as lines_games
# (pt.play, 50 ms/move, --avoid-repetition); 2200 replaces 1320 because 20M models are near 1900-2000.
if [ ! -x /opt/sf/stockfish ]; then
  mkdir -p /opt/sf/x && curl -sfL https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz | tar xz -C /opt/sf/x
  cp "$(find /opt/sf/x -type f -name 'stockfish-linux-x86-64-universal*' | head -1)" /opt/sf/stockfish && chmod +x /opt/sf/stockfish
fi
/opt/sf/stockfish <<< "quit" | head -1
nproc
s=${PAWN_PART#s}
for a in base20 ray_keys ray_nogab ray_bias refine; do
  n=${a}_s$s
  [ -e out/match_$n.json ] && continue
  [ -s data/models/${n}_ema.safetensors ] || { echo "missing model $n"; continue; }
  $PY -m pt.play data/models/${n}_ema --levels 1600 1900 2200 --games 200 --avoid-repetition \
    --stockfish /opt/sf/stockfish --json out/match_$n.json > logs/match_$n.txt 2>&1
  upload
done
