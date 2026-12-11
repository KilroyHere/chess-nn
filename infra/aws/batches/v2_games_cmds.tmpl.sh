# Protocol v2 game test (sourced by gpu_box.sh on a CPU box): pt.play vs Stockfish 19 at UCI_Elo
# 1900/2200/2500, 150 book openings x both colours (pt/openings_v2.epd), 50 ms/move, repetition filter.
# MODELS is filled in by tools/v2_games.sh; each model is data/models/<name>.safetensors.
MODELS="__MODELS__"
if [ ! -x /opt/sf/stockfish ]; then
  mkdir -p /opt/sf/x && curl -sfL https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz | tar xz -C /opt/sf/x
  cp "$(find /opt/sf/x -type f -name 'stockfish-linux-x86-64-universal*' | head -1)" /opt/sf/stockfish && chmod +x /opt/sf/stockfish
fi
/opt/sf/stockfish <<< "quit" | head -1
nproc; lscpu | grep 'Model name'
for n in $MODELS; do
  [ -e out/v2_$n.json ] && continue
  [ -s data/models/$n.safetensors ] || { echo "missing model $n"; continue; }
  $PY -m pt.play data/models/$n --levels 1900 2200 2500 --book pt/openings_v2.epd --avoid-repetition \
    --stockfish /opt/sf/stockfish --json out/v2_$n.json --pgn out/v2_$n.pgn > logs/v2_$n.txt 2>&1
  upload
done
