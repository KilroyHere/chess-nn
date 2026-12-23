# DIFF20 follow-up, box c (one L40S): diffusion with the fixed recipe (--diff-clean-board: policy and value train
# on a pass with every line token masked; the noisy pass trains only the line tokens). Same base and data as
# box b. Rules: experiments/diff20/DESIGN.md, section "Follow-up DS".
BEST="--heads 8 --rel-bias --rel-graph keys --legal-mask --pad-heads --wdl"
export PAWN_BATCH=diff20
C="--seed 0 --train $(ls data/lichess_l/train_00?.npz | tr '\n' ' ') --val data/lichess_l/val.npz --teacher-dir data/lichess_t --positions 20000000 --ckpt-every 2000 $BEST --layers 13 --dim 256 --kd-weight 0.8 --no-gab"
run d20_DS $C --line-mode diffuse --line-len 3 --line-pvs 5 --steps 2 --eval-steps 1,2,4,8 --diff-clean-board
