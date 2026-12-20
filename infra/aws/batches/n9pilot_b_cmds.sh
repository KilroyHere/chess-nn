# 9M pilot, box b (sourced by gpu_box.sh on one L40S): line refinement on the 13x256 base, 20M positions, seed 0.
# 3 prelude + 6 shared core layers x 3 repeats + 4 coda layers; 5 lines x 3 moves refined between repeats.
# Pre-registration and decision rules: experiments/n9/LEDGER.md.
BEST="--heads 8 --rel-bias --rel-graph keys --legal-mask --pad-heads --wdl"
export PAWN_BATCH=n9pilot
# lichess_l = the Lichess shards plus multi-PV lines (identical positions, checked on val), so every arm sees
# the same data; tprobs from data/lichess_t (T4, precomputed for the same shards).
C="--seed 0 --train $(ls data/lichess_l/train_00?.npz | tr '\n' ' ') --val data/lichess_l/val.npz --teacher-dir data/lichess_t --positions 20000000 --ckpt-every 2000 $BEST"
run n9_refine $C --layers 13 --dim 256 --kd-weight 0.8 --prelude 3 --core 6 --iters 3 --line-mode refine --line-len 3 --line-pvs 5 --eval-iters 2,3,6
