# DIFF20 pilot, box b (sourced by gpu_box.sh on one L40S): masked discrete diffusion over the line tokens on the
# plain 13x256 stack, then diffusion plus the world model, 20M positions, seed 0. Design and decision rules:
# experiments/diff20/DESIGN.md; code and CPU checks: experiments/diff20/IMPLEMENTATION.md.
BEST="--heads 8 --rel-bias --rel-graph keys --legal-mask --pad-heads --wdl"
export PAWN_BATCH=diff20
# lichess_l shards 000-009 carry the multi-PV lines; tprobs from data/lichess_t (T4) as in the 9M pilot.
C="--seed 0 --train $(ls data/lichess_l/train_00?.npz | tr '\n' ' ') --val data/lichess_l/val.npz --teacher-dir data/lichess_t --positions 20000000 --ckpt-every 2000 $BEST --layers 13 --dim 256 --kd-weight 0.8 --no-gab"
# 5 lines x 3 moves as 15 line tokens; validation and the default play setting use T = 2 denoising passes; the
# final puzzles are also scored at T = 1, 2, 4, 8 (policy head and the main line's first-move token).
D="--line-mode diffuse --line-len 3 --line-pvs 5 --steps 2 --eval-steps 1,2,4,8"
run d20_D $C $D
run d20_DW $C $D --world-plies 3 --world-weight 1.0
