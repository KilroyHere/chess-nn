"""Matched control for "found then discarded" (A3): is the right move in a mistake top at a middle layer more often
than the runner-up of a correctly played position is?

    PYTHONPATH=. python tools/mistakes_control.py weights/n9_full_ema <cache dir of tools/mistakes.py> experiments/interp/mistakes_control_n9

For every position in the lens groups of tools/mistakes.py, the tuned lens (same maps) gives each layer's
ranking. Reported per group, with the move's final rank fixed so like is compared with like:
  mistakes   the right move (Stockfish's best / the puzzle solution) when its final rank is 2 / 3 / 4+:
             share that was top-1 at some layer before the last
  correct    the final rank-2 / rank-3 move of correctly played positions: same share
"""

import json
import pickle
import sys

import chess
import numpy as np
import torch

from pawn.board import encode_fen, uci_to_idx
from pt.engine import legal_moves
from tools.hooked import Hooked, Val

torch.set_num_threads(4)
src, cache, out = sys.argv[1:4]
hk = Hooked(src)
L = hk.L
val = Val()
read = pickle.load(open(f"{cache}/lens_read.pkl", "rb"))
LENS = []
for sd_ in torch.load(f"{cache}/tuned_lens.pt"):
    A = torch.nn.Linear(hk.D, hk.D)
    A.load_state_dict(sd_)
    LENS.append(A.eval())


def per_layer_scores(b, a):
    with torch.no_grad():
        o = hk.run(b, a, keep=("resid",))
        return [hk.policy_from(LENS[li](o.resid[(li, "post")])) if li < L - 1 else hk.policy_from(o.resid[(li, "post")]) for li in range(L)]


def analyse(group, kind):
    """-> list of (final rank of target or None, {final rank r: was the rank-r move top-1 at a middle layer})."""
    outl = []
    for i0 in range(0, len(group), 200):
        g = group[i0:i0 + 200]
        if kind == "val":
            b, a = val.tensors([x["row"] for x in g])
            lgl = [list(val.legal(x["row"])) for x in g]
            tg = [x["best"] for x in g]
        else:
            bds = [chess.Board(x["fen"]) for x in g]
            e = [encode_fen(bd.fen()) for bd in bds]
            b = torch.tensor(np.stack([x[0] for x in e]).astype(np.int64))
            a = torch.tensor(np.array([(x[1], x[2]) for x in e], dtype=np.int64))
            lgl = [[i for i, _ in legal_moves(bd, x[3])] for bd, x in zip(bds, e)]
            tg = [uci_to_idx(x["solution"], ee[3]) for x, ee in zip(g, e)]
        S = per_layer_scores(b, a)
        for k in range(len(g)):
            lg = lgl[k]
            fin = S[-1][k, lg]
            order = [lg[j] for j in torch.argsort(-fin).tolist()]
            mids = {lg[int(S[li][k, lg].argmax())] for li in range(L - 1)}
            r_t = order.index(tg[k]) + 1 if tg[k] in order else None
            outl.append((r_t, {r: (order[r - 1] in mids) for r in (2, 3) if len(order) >= r}))
    return outl


res = {"model": src}
for name, kind in [("val mistakes", "val"), ("val correct (control)", "val"), ("puzzle first-move failures", "puz"), ("puzzle first-move successes", "puz")]:
    rr = analyse(read[name], kind)
    if "mistakes" in name or "failures" in name:
        d = {}
        for lab, cond in [("right move ends at rank 2", lambda r: r == 2), ("right move ends at rank 3", lambda r: r == 3), ("right move ends at rank 4 or lower", lambda r: r is not None and r >= 4)]:
            sel = [x for x in rr if x[0] is not None and cond(x[0])]
            # was the target top at a middle layer? recompute from stored lens reading for consistency
            d[lab] = {"n": len(sel)}
        # stored reading has the target's per-layer ranks; combine with final rank from this pass
        grp = read[name]
        for lab, cond in [("right move ends at rank 2", lambda r: r == 2), ("right move ends at rank 3", lambda r: r == 3), ("right move ends at rank 4 or lower", lambda r: r is not None and r >= 4)]:
            hits = [any(rk == 1 for rk in x["layers"]["tuned"]["rank"][:-1]) for x, (r_t, _) in zip(grp, rr) if r_t is not None and cond(r_t)]
            d[lab]["right move top-1 at a middle layer"] = float(np.mean(hits)) if hits else None
        res[name] = d
    else:
        res[name] = {f"final rank-{r} move top-1 at a middle layer": {"share": float(np.mean([x[1][r] for x in rr if r in x[1]])), "n": sum(r in x[1] for x in rr)} for r in (2, 3)}
    print(name, json.dumps(res[name]), flush=True)
json.dump(res, open(out + ".json", "w"), indent=1)
