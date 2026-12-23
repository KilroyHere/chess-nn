# Protocol-v2 games for diffusion models at several denoising step counts (DIFF20).
# Entries are name:steps[:flag]; flag nc adds --no-commit-first (first moves never filled in; DESIGN.md amendment),
# flag line adds --use-line (play the denoised main line's first-move token instead of the policy head).
#   TMPL=diff_games_cmds.tmpl.sh tools/v2_games.sh <batch> diff20 d20_D_ema:1 d20_D_ema:2 d20_D_ema:2:nc ...
MODELS="__MODELS__"
if [ ! -x /opt/sf/stockfish ]; then
  mkdir -p /opt/sf/x && curl -sfL https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz | tar xz -C /opt/sf/x
  cp "$(find /opt/sf/x -type f -name 'stockfish-linux-x86-64-universal*' | head -1)" /opt/sf/stockfish && chmod +x /opt/sf/stockfish
fi
/opt/sf/stockfish <<< "quit" | head -1
nproc; lscpu | grep 'Model name'
for spec in $MODELS; do
  IFS=: read n steps flag <<< "$spec"
  t=v2_${n}_T${steps}${flag:+_$flag}
  case $flag in nc) extra=--no-commit-first;; line) extra=--use-line;; *) extra=;; esac
  [ -e out/$t.json ] && continue
  [ -s data/models/$n.safetensors ] || { echo "missing model $n"; continue; }
  $PY -m pt.play data/models/$n --levels 1900 2200 2500 --book pt/openings_v2.epd --avoid-repetition \
    --steps $steps $extra --stockfish /opt/sf/stockfish --json out/$t.json --pgn out/$t.pgn > logs/$t.txt 2>&1
  upload
done
