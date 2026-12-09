# Best-line game test (sourced by gpu_box.sh; card: experiments/cards/lines_games.md).
# 6 EMA models from the lines batch (base, heads2, ar2 x seeds 0, 1) vs Stockfish 19 at UCI_Elo 1320/1600/1900,
# 200 games per level. Same harness and flags as the Phase 4/6 matches (pt.play, 50 ms/move, --avoid-repetition);
# 1320 replaces 2200 because these 2M-position models are far weaker than the 180M ones.
if [ ! -x /opt/sf/stockfish ]; then
  mkdir -p /opt/sf/x && curl -sfL https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz | tar xz -C /opt/sf/x
  cp "$(find /opt/sf/x -type f -name 'stockfish-linux-x86-64-universal*' | head -1)" /opt/sf/stockfish && chmod +x /opt/sf/stockfish
fi
/opt/sf/stockfish <<< "quit" | head -1
nproc
# Seeds interleaved so a partial result still compares the arms.
for s in 0 1; do
  for a in base heads2 ar2; do
    n=lines_${a}_s${s}
    [ -e out/match_$n.json ] && continue
    $PY -m pt.play data/models/${n}_ema --levels 1320 1600 1900 --games 200 --avoid-repetition \
      --stockfish /opt/sf/stockfish --json out/match_$n.json > logs/match_$n.txt 2>&1
    upload
  done
done
