# DIFF20 pilot, box a (sourced by gpu_box.sh on one L40S): line refinement without GAB, then refinement plus the
# world model, on the 13x256 base, 20M positions, seed 0. Design and decision rules: experiments/diff20/DESIGN.md;
# code and CPU checks: experiments/diff20/IMPLEMENTATION.md.
BEST="--heads 8 --rel-bias --rel-graph keys --legal-mask --pad-heads --wdl"
export PAWN_BATCH=diff20
# lichess_l shards 000-009 carry the multi-PV lines; tprobs from data/lichess_t (T4) as in the 9M pilot.
C="--seed 0 --train $(ls data/lichess_l/train_00?.npz | tr '\n' ' ') --val data/lichess_l/val.npz --teacher-dir data/lichess_t --positions 20000000 --ckpt-every 2000 $BEST --layers 13 --dim 256 --kd-weight 0.8 --no-gab"
# 3 prelude + 6 shared core layers x 3 repeats + 4 coda layers; 5 lines x 3 moves refined between repeats.
R="--prelude 3 --core 6 --iters 3 --line-mode refine --line-len 3 --line-pvs 5 --eval-iters 2,3,6"
run d20_R $C $R
# + every square predicts its piece after 1, 2, 3 plies of the main line, after every repeat.
run d20_RW $C $R --world-plies 3 --world-weight 1.0
