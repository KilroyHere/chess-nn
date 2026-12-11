"""Puzzle pilot: policy argmax vs one-ply value lookahead (our value head on each child position)."""
import csv, sys, time
import chess, numpy as np, torch
from pt.engine import Engine, legal_moves
from pt.model import load

eng = Engine(load(sys.argv[1], "cpu"))
N = int(sys.argv[2])

def child_scores(boards_moves):
    kids, idx, fixed = [], [], {}
    for j, (b, mv) in enumerate(boards_moves):
        b.push(mv)
        if b.is_checkmate(): fixed[j] = 1.0
        elif b.is_stalemate() or b.is_insufficient_material() or b.can_claim_threefold_repetition(): fixed[j] = 0.5
        else: kids.append(b.copy(stack=False)); idx.append(j)
        b.pop()
    out = np.zeros(len(boards_moves))
    if kids:
        _, v, _ = eng.logits(kids)
        out[idx] = 1 - v   # child value is the opponent's win probability
    for j, s in fixed.items(): out[j] = s
    return out

def pick(boards, mode):
    pol, val, flips = eng.logits(boards)
    res = []
    for b, lg, f in zip(boards, pol, flips):
        legal = legal_moves(b, f)
        sc = lg[[i for i, _ in legal]]
        if mode == "policy":
            res.append(legal[int(sc.argmax())][1]); continue
        k = len(legal) if mode[0] == "all" else min(mode[1], len(legal))
        top = np.argsort(-sc)[:k]
        w = child_scores([(b, legal[t][1]) for t in top])
        if mode[0] == "hyb":
            lp = sc[top] - np.logaddexp.reduce(sc)
            w = lp + mode[2] * np.log(np.clip(w, 1e-4, 1 - 1e-4) / np.clip(1 - w, 1e-4, 1))
        res.append(legal[top[int(w.argmax())]][1])
    return res

rows = list(csv.DictReader(open("data/puzzles.csv")))[:N]
modes = {"policy": "policy", "value_all": ("all",), "value_top3": ("top", 3), "value_top5": ("top", 5),
         "hyb_a0.5": ("hyb", 99, 0.5), "hyb_a1": ("hyb", 99, 1.0), "hyb_a2": ("hyb", 99, 2.0)}
for name, mode in modes.items():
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
        for i, m in zip(need, pick([boards[i] for i in need], mode) if need else []):
            boards[i].push(m)
            if m.uci() != mv[i][ply]: solved[i] = boards[i].is_checkmate()
        ply += 1
    print(f"{name:12s} {np.mean(solved):.4f}  ({time.time()-t:.0f}s)", flush=True)
