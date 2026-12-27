"""What do the 9M's bad moves have in common? One slice: positions -> chosen move -> Stockfish on both moves -> category.

    PYTHONPATH=. python tools/ws_diagnose.py START END out.jsonl STOCKFISH     (rows of data/ws/fit.npz, never dev/test)
"""
import json
import sys

import chess
import chess.engine
import numpy as np
import torch

from pawn.board import cp_to_wp
from tools.hooked import Hooked, board_of, uci_of

torch.set_num_threads(1)
torch.set_grad_enabled(False)
a, b = int(sys.argv[1]), int(sys.argv[2])
d = np.load("data/ws/fit.npz")
B, A, M, Pm, Q = (d[k][a:b] for k in ("boards", "aux", "moves", "probs", "q"))
hk = Hooked("weights/n9_full_ema")
pol = hk.batched(torch.tensor(B.astype(np.int64)), torch.tensor(A.astype(np.int64)), bs=128)[0]
sf = chess.engine.SimpleEngine.popen_uci(sys.argv[4])
sf.configure({"Threads": 1, "Hash": 32})
lim = chess.engine.Limit(nodes=60000)


def mv(bd, i):
    m = chess.Move.from_uci(uci_of(i))
    return m if m in bd.legal_moves else chess.Move(m.from_square, m.to_square, chess.QUEEN)


def ev(bd, m):
    i = sf.analyse(bd, lim, root_moves=[m])
    s = i["score"].pov(bd.turn)
    return cp_to_wp(s.score(mate_score=10000)), s.mate(), i["pv"]


with open(sys.argv[3], "w") as f:
    for r in range(b - a):
        ok = M[r] < 4096
        lg, q = M[r][ok].astype(int), Q[r][ok].astype(float)
        k = int(pol[r][lg].argmax())
        best = int(np.nanargmax(q))
        lo = q[k] if not np.isnan(q[k]) else np.nanmin(q)
        if k == best or (not np.isnan(q[k]) and q[best] - lo < 0.05):
            continue  # fine, or a known small loss; moves outside the top five always go to Stockfish
        bd = board_of(B[r], A[r])
        m, g = mv(bd, lg[k]), mv(bd, lg[best])
        vm, mm, pv = ev(bd, m)
        vg, mg, pg = ev(bd, g)
        if vg - vm < 0.05:
            continue
        rep = pv[1] if len(pv) > 1 else None
        f.write(json.dumps({"row": a + r, "fen": bd.fen(), "move": m.uci(), "best": g.uci(), "loss": round(vg - vm, 3), "v": round(vg, 3),
                            "mate_against": mm, "mate_for": mg, "pv": [x.uci() for x in pv[:6]], "pv_best": [x.uci() for x in pg[:6]],
                            "p_move": float(torch.softmax(pol[r][lg], 0)[k]), "p_best": float(torch.softmax(pol[r][lg], 0)[best])}) + "\n")
sf.quit()
