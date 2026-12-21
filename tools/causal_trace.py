"""Minimal pairs and causal tracing: where and when does the decisive information appear?

    PYTHONPATH=. python tools/causal_trace.py weights/n9_full_ema experiments/interp/trace_n9 [max_pairs]

Pairs. From DeepMind puzzles whose first move the model finds (data/puzzles.csv, position after the
opponent's setup move), remove one non-king piece (either colour, not the moving piece) such that the board
stays legal, the model's move M stays legal, and the model now plays a different move M'. Per puzzle the edit
that lowers M's logit most is kept. Stockfish 16 (depth 10) gives its best move on the edited board, so a pair
can be marked "chess-meaningful" when Stockfish also leaves M. Pairs are written to <out>_pairs.jsonl with the
puzzle split (tools/hooked.puzzle_split) for reuse in Phase B.

Tracing. Metric: logit difference LD = logit(M) - logit(M') (side-to-move frame). Clean run on the original
board (LD_c), corrupted run on the edited board (LD_x). Recovery of a patch = (LD_p - LD_x) / (LD_c - LD_x).
  relation input only   corrupted run with the relation input computed from the clean board
  residual patches      corrupted run (relations from the edited board) with the clean residual restored on
                        a group of squares after a given layer (or at the embedding): edited square; M's from-
                        and to-square; M''s from- and to-square; all other squares; all squares (sanity: 1.0).
Groups are disjoint, assigned in that priority order.
"""

import json
import sys
import time

import chess
import chess.engine
import numpy as np
import torch

from pawn.board import encode_fen, uci_to_idx
from pt.engine import legal_moves
from tools.hooked import Hooked, puzzle_split

torch.set_num_threads(4)
src, out = sys.argv[1], sys.argv[2]
MAXP = int(sys.argv[3]) if len(sys.argv) > 3 else 400
hk = Hooked(src)
L = hk.L
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
import csv

rows = list(csv.DictReader(open("data/puzzles.csv")))
rng = np.random.default_rng(5)
order = rng.permutation(len(rows))


def enc1(bd):
    b, c, e, f = encode_fen(bd.fen())
    return torch.tensor(b.astype(np.int64))[None], torch.tensor([[c, e]]), f


def logits(boards_list):
    e = [encode_fen(b.fen()) for b in boards_list]
    b = torch.tensor(np.stack([x[0] for x in e]).astype(np.int64))
    a = torch.tensor(np.array([(x[1], x[2]) for x in e], dtype=np.int64))
    pol, _ = hk.batched(b, a, bs=200)
    return pol, [x[3] for x in e]


def top_move(bd, pol_row, flip):
    lg = legal_moves(bd, flip)
    idx = [i for i, _ in lg]
    k = int(pol_row[idx].argmax())
    return lg[k][1], idx[k]


pairs = []
t0 = time.time()
for oi in order:
    if len(pairs) >= MAXP:
        break
    r = rows[oi]
    bd = chess.Board(r["FEN"])
    bd.push_uci(r["Moves"].split()[0])
    sol = r["Moves"].split()[1]
    pol, fl = logits([bd])
    M, Mi = top_move(bd, pol[0], fl[0])
    if M.uci()[:4] != sol[:4]:
        continue
    cands = []
    for sq, pc in bd.piece_map().items():
        if pc.piece_type == chess.KING or sq == M.from_square:
            continue
        e = bd.copy(stack=False)
        e.remove_piece_at(sq)
        if not e.is_valid() or M not in e.legal_moves:
            continue
        cands.append((sq, e))
    if not cands:
        continue
    pe, fe = logits([e for _, e in cands])
    best = None
    for k, (sq, e) in enumerate(cands):
        Mp, Mpi = top_move(e, pe[k], fe[k])
        if Mp == M:
            continue
        drop = float(pol[0, Mi] - pe[k, uci_to_idx(M.uci(), fe[k])])
        if best is None or drop > best[0]:
            best = (drop, sq, e, Mp)
    if best is None:
        continue
    drop, sq, e, Mp = best
    pairs.append({"id": r["PuzzleId"], "split": puzzle_split(r["PuzzleId"]), "rating": int(r["Rating"]), "clean": bd.fen(), "edited": e.fen(),
                  "removed_square": chess.square_name(sq), "removed_piece": bd.piece_at(sq).symbol(),
                  "removed_owner": "side to move" if bd.piece_at(sq).color == bd.turn else "opponent",
                  "M": M.uci(), "M_edited": Mp.uci(), "logit_drop_of_M": drop})
log(f"{len(pairs)} pairs from {oi} puzzles scanned")

# Stockfish's view of the edited board
eng = chess.engine.SimpleEngine.popen_uci("/usr/games/stockfish")
for p in pairs:
    bm = eng.play(chess.Board(p["edited"]), chess.engine.Limit(depth=10)).move
    p["stockfish_edited"] = bm.uci() if bm else None
    p["stockfish_leaves_M"] = bm is not None and bm.uci()[:4] != p["M"][:4]
eng.quit()
with open(out + "_pairs.jsonl", "w") as f:
    for p in pairs:
        f.write(json.dumps(p) + "\n")
log(f"stockfish also leaves M in {np.mean([p['stockfish_leaves_M'] for p in pairs]):.2f} of pairs")

# ---------------------------------------------------------------- tracing
def tens(fens):
    e = [encode_fen(f) for f in fens]
    return (torch.tensor(np.stack([x[0] for x in e]).astype(np.int64)), torch.tensor(np.array([(x[1], x[2]) for x in e], dtype=np.int64)), [x[3] for x in e])


bc, ac, flc = tens([p["clean"] for p in pairs])
bx, ax, flx = tens([p["edited"] for p in pairs])
Mi = torch.tensor([uci_to_idx(p["M"], f) for p, f in zip(pairs, flc)])
Mpi = torch.tensor([uci_to_idx(p["M_edited"], f) for p, f in zip(pairs, flc)])
n = len(pairs)
sq_of = lambda name, f: chess.parse_square(name) ^ (56 if f else 0)
groups = {}
taken = torch.zeros(n, 64, dtype=torch.bool)
ar = torch.arange(n)


def add(name, sqs):
    m = torch.zeros(n, 64, dtype=torch.bool)
    m[ar, sqs] = True
    m &= ~taken
    taken.__ior__(m)
    groups[name] = m


add("edited square", torch.tensor([sq_of(p["removed_square"], f) for p, f in zip(pairs, flc)]))
add("M from-square", Mi // 64)
add("M to-square", Mi % 64)
add("M' from-square", Mpi // 64)
add("M' to-square", Mpi % 64)
groups["all other squares"] = ~taken
groups["all squares"] = torch.ones(n, 64, dtype=torch.bool)

BS = 100


def ld(pol):
    return pol[ar, Mi] - pol[ar, Mpi]


with torch.no_grad():
    Rc = {}
    pols_c = []
    for i in range(0, n, BS):
        o = hk.run(bc[i:i + BS], ac[i:i + BS], keep=("resid",))
        for k, v in o.resid.items():
            Rc.setdefault(k, []).append(v)
        pols_c.append(o.pol)
    Rc = {k: torch.cat(v) for k, v in Rc.items()}
    LDc = ld(torch.cat(pols_c))
    LDx = ld(hk.batched(bx, ax, bs=BS)[0])
    denom = LDc - LDx

    def run_patch(stage_key, gmask, rel_clean=False):
        pols = []
        for i in range(0, n, BS):
            sl = slice(i, i + BS)
            kw = {}
            if stage_key is not None:
                xc, gm = Rc[stage_key][sl], gmask[sl]
                fn = lambda x, xc=xc, gm=gm: torch.where(gm[:, :, None], xc, x)
                kw["resid_patch"] = {stage_key if stage_key != "emb" else "emb": fn} if stage_key == "emb" else {(stage_key[0], stage_key[1]): fn}
            if rel_clean:
                kw["rel_boards"] = bc[sl]
            pols.append(hk.run(bx[sl], ax[sl], **kw).pol)
        return (ld(torch.cat(pols)) - LDx) / denom

    res = {"model": src, "pairs": n, "LD_clean_mean": float(LDc.mean()), "LD_edited_mean": float(LDx.mean()),
           "stockfish_also_leaves_M": float(np.mean([p["stockfish_leaves_M"] for p in pairs])),
           "removed_owner_share_opponent": float(np.mean([p["removed_owner"] == "opponent" for p in pairs])),
           "group_sizes": {k: float(v.float().sum(1).mean()) for k, v in groups.items()}}
    rc = run_patch(None, None, rel_clean=True)
    res["relation input from the clean board only"] = {"mean": float(rc.mean()), "median": float(rc.median())}
    log("relations only", res["relation input from the clean board only"])
    stages = ["emb"] + [(li, "post") for li in range(L)]
    table = {}
    for g, gm in groups.items():
        table[g] = []
        for st in stages:
            r_ = run_patch(st, gm)
            table[g].append({"stage": "embedding" if st == "emb" else f"after L{st[0] + 1}", "mean": float(r_.mean()), "median": float(r_.median())})
        log(g, " ".join(f"{x['median']:.2f}" for x in table[g]))
    res["recovery"] = table
    # same with clean relations + residual patch at the edited square only (does the residual add anything?)
    res["recovery_with_clean_relations_edited_square"] = []
    for st in stages:
        pols = []
        for i in range(0, n, BS):
            sl = slice(i, i + BS)
            xc, gm = Rc[st][sl], groups["edited square"][sl]
            fn = lambda x, xc=xc, gm=gm: torch.where(gm[:, :, None], xc, x)
            kw = {"resid_patch": {st if st == "emb" else st: fn}, "rel_boards": bc[sl]}
            pols.append(hk.run(bx[sl], ax[sl], **kw).pol)
        r_ = (ld(torch.cat(pols)) - LDx) / denom
        res["recovery_with_clean_relations_edited_square"].append({"stage": "embedding" if st == "emb" else f"after L{st[0] + 1}", "median": float(r_.median()), "mean": float(r_.mean())})
json.dump(res, open(out + ".json", "w"), indent=1)
log("wrote", out + ".json")
