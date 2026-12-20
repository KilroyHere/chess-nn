# 9M pilot, box a (sourced by gpu_box.sh on one L40S): shape, KD weight and GAB at 20M positions, seed 0.
# Pre-registration and decision rules: experiments/n9/LEDGER.md.
BEST="--heads 8 --rel-bias --rel-graph keys --legal-mask --pad-heads --wdl"
export PAWN_BATCH=n9pilot
# lichess_l = the Lichess shards plus multi-PV lines (identical positions, checked on val), so every arm sees
# the same data; tprobs from data/lichess_t (T4, precomputed for the same shards).
C="--seed 0 --train $(ls data/lichess_l/train_00?.npz | tr '\n' ' ') --val data/lichess_l/val.npz --teacher-dir data/lichess_t --positions 20000000 --ckpt-every 2000 $BEST"
run n9_w256 $C --layers 13 --dim 256 --kd-weight 0.8
run n9_d18 $C --layers 18 --dim 216 --kd-weight 0.8
run n9_kd3 $C --layers 13 --dim 256 --kd-weight 0.3
run n9_nogab $C --layers 13 --dim 256 --no-gab --kd-weight 0.8
