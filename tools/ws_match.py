"""Head-to-head, one pass each, over a slice of a book; run slices in parallel processes and pool with `sum`.

    PYTHONPATH=. python tools/ws_match.py play A B book start end out.json
    PYTHONPATH=. python tools/ws_match.py sum out_*.json      # Elo A - B, interval over opening pairs
"""
import json
import math
import sys

import chess
import numpy as np
import torch

if sys.argv[1] == "play":
    torch.set_num_threads(1)
    from pt.engine import Engine
    from pt.model import load

    a, b, book, s, e, out = sys.argv[2:8]
    eng = [Engine(load(a), batch=64), Engine(load(b), batch=64)]
    fens = [l.strip() for l in open(book) if l.strip()][int(s):int(e)]
    boards = [chess.Board(f) for f in fens for _ in range(2)]
    awhite = [i % 2 == 0 for i in range(len(boards))]
    while True:
        live = [i for i, x in enumerate(boards) if not x.is_game_over(claim_draw=True) and len(x.move_stack) < 400]
        if not live:
            break
        todo = [[], []]
        for i in live:
            todo[0 if (boards[i].turn == chess.WHITE) == awhite[i] else 1].append(i)
        for k in (0, 1):
            for i, m in zip(todo[k], eng[k].best_moves([boards[i] for i in todo[k]], 0.0, None, True)):
                boards[i].push(m)
    pts = []
    for x, w in zip(boards, awhite):
        o = x.outcome(claim_draw=True)
        pts.append(0.5 if o is None or o.winner is None else float(o.winner == (chess.WHITE if w else chess.BLACK)))
    json.dump({"a": a, "b": b, "start": int(s), "pts": pts}, open(out, "w"))
else:
    p = np.concatenate([json.load(open(f))["pts"] for f in sys.argv[2:]])
    pair = p.reshape(-1, 2).mean(1)
    s, se = pair.mean(), pair.std(ddof=1) / math.sqrt(len(pair))
    el = lambda x: 400 * math.log10(x / (1 - x))
    print(f"{len(p)} games +{int((p == 1).sum())} ={int((p == .5).sum())} -{int((p == 0).sum())} score {s:.4f} "
          f"Elo {el(s):+.1f} (95% CI {el(s - 1.96 * se):+.1f} to {el(s + 1.96 * se):+.1f})")
