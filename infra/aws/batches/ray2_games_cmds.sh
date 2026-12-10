# Game test for raystack20 and ray180 (sourced by gpu_box.sh on a CPU box), same harness as big20_games:
# pt.play vs Stockfish 19 at UCI_Elo 1600/1900/2200, 200 games per level, 50 ms/move, --avoid-repetition.
# PAWN_PART=stack: ray_stack_s0/s1 (EMA). PAWN_PART=full: keys180 (weights picked as in Phase 4) and
# p4_full (data/models/p4_final, the EMA weights Phase 4 picked), replayed so both share this harness.
if [ ! -x /opt/sf/stockfish ]; then
  mkdir -p /opt/sf/x && curl -sfL https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz | tar xz -C /opt/sf/x
  cp "$(find /opt/sf/x -type f -name 'stockfish-linux-x86-64-universal*' | head -1)" /opt/sf/stockfish && chmod +x /opt/sf/stockfish
fi
/opt/sf/stockfish <<< "quit" | head -1
nproc
case $PAWN_PART in
  stack) M="ray_stack_s0_ema ray_stack_s1_ema" ;;
  full) M="keys180_final p4_final" ;;
esac
for n in $M; do
  [ -e out/match_$n.json ] && continue
  [ -s data/models/$n.safetensors ] || { echo "missing model $n"; continue; }
  $PY -m pt.play data/models/$n --levels 1600 1900 2200 --games 200 --avoid-repetition \
    --stockfish /opt/sf/stockfish --json out/match_$n.json > logs/match_$n.txt 2>&1
  upload
done
