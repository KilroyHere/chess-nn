"""Puzzle pilot for a two-ply lookahead: our top k1 policy moves, the opponent's top k2 replies to each
(by the same policy), the value head on each grandchild. Compared with the one-ply hybrid (pt.engine).

    PYTHONPATH=. python tools/lookahead2_puzzles.py data/models/keys180_final 2000
"""
import csv, sys, time
import chess, numpy as np
from pt.engine import Engine, legal_moves
from pt.model import load

eng = Engine(load(sys.argv[1], "cpu"))
N = int(sys.argv[2])
A = 2.0


def logit(w):
    w = np.clip(w, 1e-4, 1 - 1e-4)
    return np.log(w / (1 - w))


def terminal(b):
    if b.is_checkmate():
        return 1.0  # the side that just moved won
    if b.is_stalemate() or b.is_insufficient_material() or b.can_claim_threefold_repetition():
        return 0.5
    return None


def pick(boards, k1, k2, mode):
    pol, _, flips = eng.logits(boards)
    plans, kids = [], []
    for b, lg, f in zip(boards, pol, flips):
        legal = legal_moves(b, f)
        sc = lg[[i for i, _ in legal]]
        top = np.argsort(-sc)[:k1]
        lp = sc[top] - np.logaddexp.reduce(sc)
        ent = []
        for t in top:
            b.push(legal[t][1])
            tv = terminal(b)
            ent.append(tv if tv is not None else len(kids))
            if tv is None:
                kids.append(b.copy())
            b.pop()
        plans.append((legal, top, lp, ent))
    # one pass over the children: their value (one-ply score) and the opponent's policy
    kpol, kval, kflip = eng.logits(kids) if kids else ([], [], [])
    gks, gown = [], []
    kinfo = []
    for c, (kb, lg, f) in enumerate(zip(kids, kpol, kflip)):
        legal = legal_moves(kb, f)
        sc = lg[[i for i, _ in legal]]
        top = np.argsort(-sc)[:k2]
        lp = sc[top] - np.logaddexp.reduce(sc)
        vals = []
        for t in top:
            kb.push(legal[t][1])
            tv = terminal(kb)
            if tv is not None:
                vals.append(1.0 - tv)  # from our side: opponent mating us -> 0
            else:
                vals.append(None); gks.append(kb.copy(stack=False)); gown.append((c, len(vals) - 1))
            kb.pop()
        kinfo.append([lp, vals])
    if gks:
        _, gv, _ = eng.logits(gks)
        for (c, j), v in zip(gown, gv):
            kinfo[c][1][j] = float(v)  # grandchild: we are to move again, value is ours
    out = []
    for legal, top, lp, ent in plans:
        s = np.zeros(len(top))
        for j, e in enumerate(ent):
            if isinstance(e, float):
                s[j] = e
                continue
            one = 1.0 - float(kval[e])
            olp, vals = kinfo[e]
            vals = np.array(vals)
            if mode == "min":
                two = vals.min()
            else:  # the opponent picks its reply with the same hybrid rule
                two = vals[int(np.argmax(olp + A * logit(1 - vals)))]
            s[j] = two if mode != "mix" else 0.5 * (one + vals[int(np.argmax(olp + A * logit(1 - vals)))])
        out.append(legal[top[int(np.argmax(lp + A * logit(s)))]][1])
    return out


rows = list(csv.DictReader(open("data/puzzles.csv")))[:N]
for k1, k2, mode in [(5, 3, "min"), (5, 3, "hyb"), (5, 3, "mix"), (5, 5, "hyb"), (8, 3, "hyb")]:
    t = time.time()
    boards = [chess.Board(r["FEN"]) for r in rows]; mv = [r["Moves"].split() for r in rows]
    solved = [None] * len(rows); ply = 0
    while any(s is None for s in solved):
        need = []
        for i in range(len(rows)):
            if solved[i] is not None: continue
            if ply >= len(mv[i]): solved[i] = True
            elif ply % 2 == 0: boards[i].push_uci(mv[i][ply])
            else: need.append(i)
        for i, m in zip(need, pick([boards[i] for i in need], k1, k2, mode) if need else []):
            boards[i].push(m)
            if m.uci() != mv[i][ply]: solved[i] = boards[i].is_checkmate()
        ply += 1
    print(f"k1={k1} k2={k2} {mode:4s} {np.mean(solved):.4f}  ({time.time()-t:.0f}s)", flush=True)
