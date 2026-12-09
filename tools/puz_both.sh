# usage: puz_both.sh <torch weights> <mlx weights> <n>
cd /tmp/claude-0/s/825374009514/scratchpad
PYTHONPATH=work/pawn venv/bin/python -c "
import sys; from pt.model import load; from pt.engine import Engine, puzzle_accuracy
r=puzzle_accuracy(Engine(load('$1')), 'data/puzzles.csv', limit=$3); print('torch', r if not isinstance(r,tuple) else r[0])"
PYTHONPATH=work/pawn mlxenv/bin/python -c "
from pawn.model import load; from pawn.engine import Engine, puzzle_accuracy
r=puzzle_accuracy(Engine(load('$2')), 'data/puzzles.csv', limit=$3); print('mlx  ', r if not isinstance(r,tuple) else r[0])"
