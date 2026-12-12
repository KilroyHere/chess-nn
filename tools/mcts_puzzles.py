"""Puzzle sweep for the MCTS player (pt/mcts.py): accuracy and evaluations per setting on the first N puzzles.

    PYTHONPATH=. python tools/mcts_puzzles.py data/models/l1_d14_ema 1000 "128:2.0:0.3:1.0" "128:1.0:0.3:1.0" ...
each setting is sims:c_puct:fpu:policy_temp.
"""
import json, sys, time
from pt.engine import puzzle_accuracy
from pt.mcts import MCTSEngine
from pt.model import load

m = load(sys.argv[1], "cpu"); m.eval()
n = int(sys.argv[2])
for spec in sys.argv[3:]:
    sims, c, fpu, temp = spec.split(":")
    e = MCTSEngine(m, sims=int(sims), c_puct=float(c), fpu=float(fpu), policy_temp=float(temp))
    t = time.time()
    acc, bands = puzzle_accuracy(e, limit=n)
    print(json.dumps({"spec": spec, "acc": round(acc, 4), "evals": e.evals, "sec": round(time.time() - t), "bands": bands}), flush=True)
