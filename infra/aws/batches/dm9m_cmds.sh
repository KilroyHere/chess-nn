# DeepMind 9M baseline (sourced by gpu_box.sh on a CPU box): protocol v2 games vs Stockfish 19 for DeepMind's
# released 9M action-value model, then a 300-game head-to-head match keys180_final vs dm9m from the v2 book.
if [ ! -x /opt/sf/stockfish ]; then
  mkdir -p /opt/sf/x && curl -sfL https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz | tar xz -C /opt/sf/x
  cp "$(find /opt/sf/x -type f -name 'stockfish-linux-x86-64-universal*' | head -1)" /opt/sf/stockfish && chmod +x /opt/sf/stockfish
fi
nproc; lscpu | grep 'Model name'; $PY --version
mkdir -p /opt/dm/pkg /opt/dm/ckpt
[ -d /opt/dm/src ] || git clone -q --depth 1 https://github.com/google-deepmind/searchless_chess.git /opt/dm/src
ln -sfn /opt/dm/src /opt/dm/pkg/searchless_chess
[ -d /opt/dm/ckpt/9M ] || { curl -sfL -o /opt/dm/ckpt/9M.zip https://storage.googleapis.com/searchless_chess/checkpoints/9M.zip && (cd /opt/dm/ckpt && unzip -q 9M.zip); }
$PY -m pip install -q "jax[cpu]" dm-haiku orbax-checkpoint jaxtyping chex scipy 2>&1 | tail -3
$PY -c "import torch, numpy, jax; print('torch', torch.__version__, 'numpy', numpy.__version__, 'jax', jax.__version__)" || exit 1
export DM_SRC=/opt/dm/pkg DM_CKPT=/opt/dm/ckpt/9M
if [ ! -e out/match_keys180_dm9m.json ]; then
  $PY -m pt.match data/models/keys180_final dm9m --book pt/openings_v2.epd --json out/match_keys180_dm9m.json \
    --pgn out/match_keys180_dm9m.pgn > logs/match_keys180_dm9m.txt 2>&1
  upload
fi
if [ ! -e out/v2_dm9m.json ]; then
  $PY -m pt.play dm9m --levels 1900 2200 2500 --book pt/openings_v2.epd --stockfish /opt/sf/stockfish \
    --json out/v2_dm9m.json --pgn out/v2_dm9m.pgn > logs/v2_dm9m.txt 2>&1
  upload
fi
