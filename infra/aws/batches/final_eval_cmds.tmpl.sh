# Final-candidate evaluation (sourced by gpu_box.sh on a CPU box). For each model in MODELS:
#   1. protocol v2 one-pass (headline): pt.play vs Stockfish 19 at 1900/2200/2500, 150 openings x both colours;
#   2. protocol v2 with one-ply value lookahead over the top 5 policy moves (reported separately);
#   3. 300-game matches vs DeepMind's 9M model, one-pass and with lookahead.
MODELS="__MODELS__"
if [ ! -x /opt/sf/stockfish ]; then
  mkdir -p /opt/sf/x && curl -sfL https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz | tar xz -C /opt/sf/x
  cp "$(find /opt/sf/x -type f -name 'stockfish-linux-x86-64-universal*' | head -1)" /opt/sf/stockfish && chmod +x /opt/sf/stockfish
fi
nproc; lscpu | grep 'Model name'
for n in $MODELS; do
  [ -s data/models/$n.safetensors ] || { echo "missing model $n"; continue; }
  for k in 0 5; do
    t=v2_$n; [ $k = 0 ] || t=v2_${n}_la$k
    [ -e out/$t.json ] && continue
    $PY -m pt.play data/models/$n --levels 1900 2200 2500 --book pt/openings_v2.epd --avoid-repetition \
      --lookahead $k --la-weight 2 --stockfish /opt/sf/stockfish --json out/$t.json --pgn out/$t.pgn > logs/$t.txt 2>&1
    upload
  done
done
mkdir -p /opt/dm/pkg /opt/dm/ckpt
[ -d /opt/dm/src ] || git clone -q --depth 1 https://github.com/google-deepmind/searchless_chess.git /opt/dm/src
ln -sfn /opt/dm/src /opt/dm/pkg/searchless_chess
[ -d /opt/dm/ckpt/9M ] || { curl -sfL -o /opt/dm/ckpt/9M.zip https://storage.googleapis.com/searchless_chess/checkpoints/9M.zip && (cd /opt/dm/ckpt && unzip -q 9M.zip); }
$PY -m pip install -q "jax[cpu]" dm-haiku orbax-checkpoint jaxtyping chex scipy 2>&1 | tail -3
export DM_SRC=/opt/dm/pkg DM_CKPT=/opt/dm/ckpt/9M
for n in $MODELS; do
  for s in "" "@la5"; do
    t=match_${n}${s/@/_}_dm9m
    [ -e out/$t.json ] && continue
    $PY -m pt.match "data/models/$n$s" dm9m --book pt/openings_v2.epd --json out/$t.json --pgn out/$t.pgn > logs/$t.txt 2>&1
    upload
  done
done
