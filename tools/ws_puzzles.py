"""First-move accuracy on the fixed test half of the puzzles, paired:  python tools/ws_puzzles.py BASE EDIT [EDIT ...]"""
import csv
import sys

import chess
import torch

from pt.engine import Engine
from pt.model import load

rows = [r for r in csv.DictReader(open("experiments/interp/mistakes_n9_puzzles.csv")) if r["split"] == "test"]
base = None
for p in sys.argv[1:]:
    mv = Engine(load(p), batch=128).best_moves([chess.Board(r["fen"]) for r in rows])
    ok = torch.tensor([m.uci()[:4] == r["solution_first_move"][:4] for m, r in zip(mv, rows)]).float()
    base = ok if base is None else base
    d = ok - base
    print(f"{p:28s} {len(ok)} puzzles, right {ok.mean():.2%}, change {d.mean() * 100:+.2f} +/- {d.std() / len(d) ** 0.5 * 100:.2f} (fixed {int((d > 0).sum())}, broken {int((d < 0).sum())})", flush=True)
