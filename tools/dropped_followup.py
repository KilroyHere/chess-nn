"""A10 follow-up: what kind of move does the last MLP override? (CPU)

    PYTHONPATH=. python tools/dropped_followup.py weights/n9_full_ema experiments/interp/dropped_followup_n9

For puzzle first-move failures whose solution R was the tuned lens's top move at some middle layer (A3/A10),
and for successes as reference, classify R and the played move W:
  hangs        after the move, the moved piece stands on a square the opponent attacks, and either no own
               piece defends it or the cheapest attacker is worth less than it (a sacrifice-like move by a
               simple static test; king moves excluded)
  capture / check
and the puzzle's Lichess themes (sacrifice, quietMove, defensiveMove). Then mean-ablate the last-layer MLP and
record which failures it fixes and which successes it breaks, by those categories.
"""

import csv
import json
import sys

import chess
import numpy as np
import torch

from pawn.board import encode_fen, uci_to_idx
from pt.engine import legal_moves
from tools.hooked import Hooked, Val, splits

torch.set_num_threads(4)
src, out = sys.argv[1], sys.argv[2]
hk = Hooked(src)
L = hk.L
val = Val()
VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100}
rows = list(csv.DictReader(open("experiments/interp/mistakes_n9_puzzles.csv")))
for r in rows:
    r["ranks"] = [int(x) for x in r["tuned_lens_rank_of_solution_by_layer"].split()] if r["tuned_lens_rank_of_solution_by_layer"] else None
dropped = [r for r in rows if r["first_move_ok"] == "0" and r["ranks"] and any(x == 1 for x in r["ranks"][:-1])]
succ = [r for r in rows if r["first_move_ok"] == "1" and r["ranks"]]

mlp_mean = torch.zeros(hk.D, dtype=torch.float64)
with torch.no_grad():
    dv = splits(len(val))["dev"][:1000]
    for i in range(0, 1000, 100):
        mlp_mean += hk.run(*val.tensors(dv[i:i + 100]), keep=("mlp_out",)).mlp_out[L - 1].double().sum((0, 1))
mlp_mean = (mlp_mean / (1000 * 64)).float()


def to_move(bd, u):
    m = chess.Move.from_uci(u[:4])
    pc = bd.piece_at(m.from_square)
    if pc and pc.piece_type == chess.PAWN and chess.square_rank(m.to_square) in (0, 7):
        m.promotion = chess.QUEEN
    return m


def classify(bd, m):
    pc = bd.piece_at(m.from_square)
    cap, chk = bd.is_capture(m), bd.gives_check(m)
    b2 = bd.copy(stack=False)
    b2.push(m)
    hangs = False
    if pc.piece_type != chess.KING:
        atk = b2.attackers(b2.turn, m.to_square)  # opponent (now to move) attacks the moved piece
        if atk:
            dfd = b2.attackers(not b2.turn, m.to_square)
            cheapest = min(VAL[b2.piece_at(s).piece_type] for s in atk)
            hangs = (not dfd) or cheapest < VAL[pc.piece_type if not m.promotion else chess.QUEEN]
    return {"hangs": hangs, "capture": cap, "check": chk}


def run(group, kind):
    bds = [chess.Board(r["fen"]) for r in group]
    e = [encode_fen(bd.fen()) for bd in bds]
    b = torch.tensor(np.stack([x[0] for x in e]).astype(np.int64))
    a = torch.tensor(np.array([(x[1], x[2]) for x in e], dtype=np.int64))
    lgl = [[i for i, _ in legal_moves(bd, x[3])] for bd, x in zip(bds, e)]
    R = [uci_to_idx(r["solution_first_move"], x[3]) for r, x in zip(group, e)]
    with torch.no_grad():
        p0 = hk.batched(b, a)[0]
        p1 = hk.batched(b, a, mlp_patch={L - 1: mlp_mean})[0]
    recs = []
    for k, (r, bd, lg) in enumerate(zip(group, bds, lgl)):
        if R[k] not in lg:
            continue
        top0 = lg[int(p0[k, lg].argmax())]
        top1 = lg[int(p1[k, lg].argmax())]
        Rm = to_move(bd, r["solution_first_move"])
        Wm = to_move(bd, r["model_move"])
        recs.append({"R": classify(bd, Rm), "W": classify(bd, Wm) if kind == "fail" else None, "themes": r["themes"].split(),
                     "right after ablation": top1 == R[k], "right before": top0 == R[k]})
    return recs


F_ = run(dropped, "fail")
S_ = run(succ, "succ")
res = {"model": src, "dropped failures": len(F_), "successes": len(S_)}


def share(xs, f):
    xs = list(xs)
    return float(np.mean([f(x) for x in xs])) if xs else None


res["right move R is sacrifice-like (hangs)"] = {"dropped failures": share(F_, lambda x: x["R"]["hangs"]), "successes": share(S_, lambda x: x["R"]["hangs"])}
res["played move W is sacrifice-like (hangs), dropped failures"] = share(F_, lambda x: x["W"]["hangs"])
res["R is a capture"] = {"dropped failures": share(F_, lambda x: x["R"]["capture"]), "successes": share(S_, lambda x: x["R"]["capture"])}
res["R gives check"] = {"dropped failures": share(F_, lambda x: x["R"]["check"]), "successes": share(S_, lambda x: x["R"]["check"])}
res["W is a capture (dropped failures)"] = share(F_, lambda x: x["W"]["capture"])
for t in ("sacrifice", "quietMove", "defensiveMove", "mateIn1", "mateIn2", "fork"):
    res[f"theme {t}"] = {"dropped failures": share(F_, lambda x: t in x["themes"]), "successes": share(S_, lambda x: t in x["themes"])}
fix = {}
for lab, f in [("R hangs", lambda x: x["R"]["hangs"]), ("R does not hang", lambda x: not x["R"]["hangs"]),
               ("R is a capture", lambda x: x["R"]["capture"]), ("R is quiet (no capture, no check)", lambda x: not x["R"]["capture"] and not x["R"]["check"]),
               ("R gives check", lambda x: x["R"]["check"]), ("theme sacrifice", lambda x: "sacrifice" in x["themes"]), ("all", lambda x: True)]:
    sel = [x for x in F_ if f(x)]
    sel_s = [x for x in S_ if f(x)]
    fix[lab] = {"n failures": len(sel), "failures fixed by removing the last MLP": share(sel, lambda x: x["right after ablation"]),
                "n successes": len(sel_s), "successes broken": share(sel_s, lambda x: not x["right after ablation"])}
res["last-MLP ablation by category"] = fix
print(json.dumps(res, indent=1))
json.dump(res, open(out + ".json", "w"), indent=1)
