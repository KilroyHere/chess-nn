# One-ply value lookahead (LA1): protocol v2 games for keys180_final with --lookahead 999 (all legal moves)
# and --lookahead 5 (top 5 policy moves), hybrid weight 2. Same Stockfish settings as v2_games_cmds.tmpl.sh.
if [ ! -x /opt/sf/stockfish ]; then
  mkdir -p /opt/sf/x && curl -sfL https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz | tar xz -C /opt/sf/x
  cp "$(find /opt/sf/x -type f -name 'stockfish-linux-x86-64-universal*' | head -1)" /opt/sf/stockfish && chmod +x /opt/sf/stockfish
fi
nproc; lscpu | grep 'Model name'
for k in 999 5; do
  n=keys180_final_la$k
  [ -e out/v2_$n.json ] && continue
  $PY -m pt.play data/models/keys180_final --levels 1900 2200 2500 --book pt/openings_v2.epd --avoid-repetition \
    --lookahead $k --la-weight 2 --stockfish /opt/sf/stockfish --json out/v2_$n.json --pgn out/v2_$n.pgn > logs/v2_$n.txt 2>&1
  upload
done
