# Phase 3 commands (sourced by gpu_box.sh, which defines run()).
# ChessBench train files hold ~1 (position, move) pair per position (the 15B pairs are shuffled across
# all 2,148 files), so they can't give all-move soft policy targets. Instead they supervise the
# action-value (q) head only (probs = 0, value = NaN; train.py skips those terms).
BEST="--heads 8 --rel-bias --legal-mask"
LV="--val data/lichess/val.npz data/cb/test_test.npz"
LI="data/lichess/train_00[0-9].npz"
COMMON="--seed 0 $LV --puzzles-every 100000 --resident 12000000 $BEST"

# 3a: q head as an auxiliary target on the Lichess multi-PV evals (~2 known q per position).
run p3_q20 --train "$LI" --positions 20000000 --q-weight 1 $COMMON

# Wait for the ChessBench action-value shards (converted in parallel and uploaded to S3).
n_av() { ls data/cbav/av_*.npz 2>/dev/null | wc -l; }
until [ $(n_av) -ge 20 ]; do
  grep '^data/cbav/' /root/map.txt | while read f u; do [ -s "$f" ] || { curl -sf -o "$f.part" "$u" && mv "$f.part" "$f"; }; done
  [ $(n_av) -ge 20 ] || sleep 120
done
AV="data/cbav/av_*.npz"

# 3b: DeepMind-style action-value only (q head; play by argmax q), ~21M pairs, 20M samples.
run p3_avonly20 --train "$AV" --positions 20000000 --q-weight 1 $COMMON
# 3c: Lichess targets + ChessBench action values (~50/50 mix), 40M samples = same 20M Lichess exposure.
run p3_avmix40 --train "$LI" "$AV" --positions 40000000 --q-weight 1 $COMMON
