"""Mistake catalogue and layer-by-layer reading of the mistakes (CPU; Stockfish 16 at fixed depth for move
values the validation file does not carry).

    PYTHONPATH=. python tools/mistakes.py weights/n9_full_ema experiments/interp/mistakes_n9 [stage ...]

Stages (each caches to <out>_cache/ so later stages rerun cheaply): val puzzles sf lens mcts reply report.

Definitions
  win probability (wp)   side to move's chance, from Lichess's centipawn curve (pawn/board.cp_to_wp); mate = 1/0.
  val positions          the fixed 'test' split of data/lichess/val.npz (10,000 rows, tools/hooked.splits).
                         The model's move is the policy argmax over legal moves (one forward pass).
  loss                   wp(best move) - wp(model's move), both from the same source: the file's deep Lichess
                         cloud values when both moves are among its stored lines, else Stockfish 16 at depth
                         SF_DEPTH on both children. 'mistake' = loss >= 0.10 (10 points of win probability),
                         'inaccuracy' 0.03-0.10, 'ok' below.
  puzzles                data/puzzles.csv (DeepMind's 10K Lichess puzzles), themes joined from the Lichess puzzle
                         database (data/puzzle_themes.csv). Scored by DeepMind's protocol (full line, any mate
                         counts) and, for the layer reading, on the first move the solver must find.
  splits                 puzzles: 'dev' / 'test' by a fixed hash of PuzzleId (half each); val: as tools/hooked.
"""

import csv
import hashlib
import json
import math
import os
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine
import numpy as np
import torch
import torch.nn.functional as F

from pawn.board import cp_to_wp, encode_fen, uci_to_idx
from pt.engine import Engine, legal_moves, puzzle_accuracy
from tools.hooked import Hooked, Val, board_of, idx_of, puzzle_split, splits, uci_of

torch.set_num_threads(4)
src, out = sys.argv[1], sys.argv[2]
STAGES = sys.argv[3:] or ["val", "puzzles", "sf", "lens", "mcts", "reply", "report"]
SF = "/usr/games/stockfish"
SF_DEPTH = 12
N_MCTS = 400
MISTAKE, INACC = 0.10, 0.03
cache = out + "_cache"
os.makedirs(cache, exist_ok=True)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
hk = Hooked(src)
L = hk.L
val = Val()
sp = splits(len(val))
TEST = sp["test"]


def save(name, obj):
    pickle.dump(obj, open(f"{cache}/{name}.pkl", "wb"))


def load_(name):
    return pickle.load(open(f"{cache}/{name}.pkl", "rb"))


def enc(boards_):
    """chess.Board list -> model tensors (+ flips)."""
    e = [encode_fen(b.fen()) for b in boards_]
    return (torch.tensor(np.stack([x[0] for x in e]).astype(np.int64)), torch.tensor(np.array([(x[1], x[2]) for x in e], dtype=np.int64)),
            [x[3] for x in e])


def legal_idx(bd, flip):
    return [(i, mv) for i, mv in legal_moves(bd, flip)]


# ----------------------------------------------------------------------------- stage val: one-pass moves
if "val" in STAGES:
    rows = TEST
    pol, v = hk.batched(*val.tensors(rows), bs=200)
    recs = []
    for r, i in enumerate(rows):
        lg = val.legal(i)
        sc = pol[r, lg]
        top = int(lg[int(sc.argmax())])
        p = torch.softmax(sc, 0)
        q = val.q[i][: len(lg)]
        best = val.best(i)
        recs.append({"row": int(i), "model": top, "best": best, "p_model": float(p.max()),
                     "p_best": float(p[list(lg).index(best)]), "value_logit": float(v[r]),
                     "q_model": float(q[list(lg).index(top)]), "q_best": float(np.nanmax(q)) if not np.all(np.isnan(q)) else float("nan")})
    save("val", recs)
    log(f"val: {len(recs)} positions, agreement {np.mean([x['model'] == x['best'] for x in recs]):.3f}")

# ----------------------------------------------------------------------------- stage puzzles
if "puzzles" in STAGES:
    themes = {r["PuzzleId"]: r["Themes"].split() for r in csv.DictReader(open("data/puzzle_themes.csv"))}
    prow = list(csv.DictReader(open("data/puzzles.csv")))
    pp = {}
    acc, bands = puzzle_accuracy(Engine(hk.m, batch=512), "data/puzzles.csv", per_puzzle=pp)
    log(f"puzzles: solved {acc:.3f}")
    # first move to find: after the opponent's setup move
    boards_ = []
    for r in prow:
        bd = chess.Board(r["FEN"])
        bd.push_uci(r["Moves"].split()[0])
        boards_.append(bd)
    recs = []
    for i0 in range(0, len(boards_), 500):
        chunk = boards_[i0:i0 + 500]
        b, a, flips = enc(chunk)
        with torch.no_grad():
            o = hk.run(b, a)
        for k, bd in enumerate(chunk):
            r = prow[i0 + k]
            lg = legal_idx(bd, flips[k])
            idxs = [x for x, _ in lg]
            sc = o.pol[k, idxs]
            p = torch.softmax(sc, 0)
            top = lg[int(sc.argmax())][1]
            sol = r["Moves"].split()[1]
            sol_i = uci_to_idx(sol, flips[k])
            bd.push(top)
            mate = bd.is_checkmate()
            bd.pop()
            recs.append({"id": r["PuzzleId"], "rating": int(r["Rating"]), "themes": themes.get(r["PuzzleId"], []),
                         "fen": bd.fen(), "flip": flips[k], "solution": sol, "model": top.uci(),
                         "first_ok": top.uci()[:4] == sol[:4] or mate, "solved": bool(pp["solved"][i0 + k]),
                         "p_solution": float(p[idxs.index(sol_i)]) if sol_i in idxs else 0.0,
                         "rank_solution": int((sc > sc[idxs.index(sol_i)]).sum()) + 1 if sol_i in idxs else -1,
                         "split": puzzle_split(r["PuzzleId"])})
    save("puzzles", {"recs": recs, "accuracy": acc, "bands": bands})
    log(f"puzzles: first move right {np.mean([x['first_ok'] for x in recs]):.3f}")


# ----------------------------------------------------------------------------- stage sf: values for the model's moves
def sf_child_wp(engines, jobs):
    """jobs: list of (fen, uci). -> side-to-move-before-the-move win probability after playing uci, at SF_DEPTH."""
    def one(k_job):
        k, (fen, uci) = k_job
        eng = engines[k % len(engines)]
        bd = chess.Board(fen)
        bd.push_uci(uci)
        if bd.is_checkmate():
            return 1.0
        if bd.is_stalemate() or bd.is_insufficient_material():
            return 0.5
        info = eng.analyse(bd, chess.engine.Limit(depth=SF_DEPTH))
        sc = info["score"].pov(not bd.turn)  # the mover's point of view
        if sc.is_mate():
            return 1.0 if sc.mate() > 0 else 0.0
        return cp_to_wp(sc.score())
    out_ = [None] * len(jobs)
    # each engine is used by one thread at a time: chunk the jobs by engine
    def worker(e):
        for k in range(e, len(jobs), len(engines)):
            out_[k] = one((k, jobs[k]))
    with ThreadPoolExecutor(len(engines)) as ex:
        list(ex.map(worker, range(len(engines))))
    return out_


def sf_best(engines, fens):
    """Stockfish's best move (uci) for each fen at SF_DEPTH."""
    out_ = [None] * len(fens)

    def worker(e):
        for k in range(e, len(fens), len(engines)):
            bd = chess.Board(fens[k])
            if bd.is_game_over():
                continue
            out_[k] = engines[e].play(bd, chess.engine.Limit(depth=SF_DEPTH)).move.uci()
    with ThreadPoolExecutor(len(engines)) as ex:
        list(ex.map(worker, range(len(engines))))
    return out_


def open_engines(n=4):
    es = [chess.engine.SimpleEngine.popen_uci(SF) for _ in range(n)]
    for e in es:
        e.configure({"Threads": 1, "Hash": 16})
    return es


if "sf" in STAGES:
    recs = load_("val")
    es = open_engines()
    jobs, who = [], []
    for k, x in enumerate(recs):
        if x["model"] == x["best"]:
            x["loss"], x["loss_source"] = 0.0, "same move"
            continue
        if not math.isnan(x["q_model"]) and not math.isnan(x["q_best"]):
            x["loss"], x["loss_source"] = max(0.0, x["q_best"] - x["q_model"]), "lichess cloud"
            continue
        fen = board_of(val.boards[x["row"]], val.aux[x["row"]]).fen()
        jobs += [(fen, uci_of(x["best"])), (fen, uci_of(x["model"]))]
        who.append(k)
    # fix promotions (the index format drops them): queen promotion when a pawn reaches the last rank
    def fixp(fen, uci):
        bd = chess.Board(fen)
        mv = chess.Move.from_uci(uci)
        pc = bd.piece_at(mv.from_square)
        if pc and pc.piece_type == chess.PAWN and chess.square_rank(mv.to_square) in (0, 7):
            mv.promotion = chess.QUEEN
        return mv.uci()
    jobs = [(f, fixp(f, u)) for f, u in jobs]
    log(f"sf: {len(who)} positions need Stockfish ({len(jobs)} evaluations at depth {SF_DEPTH})")
    wps = sf_child_wp(es, jobs)
    for n, k in enumerate(who):
        wb, wm = wps[2 * n], wps[2 * n + 1]
        recs[k]["loss"], recs[k]["loss_source"] = max(0.0, wb - wm), f"stockfish 16 depth {SF_DEPTH}"
        recs[k]["sf_wp_best"], recs[k]["sf_wp_model"] = wb, wm
    for x in recs:
        x["class"] = "mistake" if x["loss"] >= MISTAKE else ("inaccuracy" if x["loss"] >= INACC else "ok")
    save("val_sf", recs)
    for e in es:
        e.quit()
    log("sf: " + ", ".join(f"{c} {np.mean([x['class'] == c for x in recs]):.3f}" for c in ["ok", "inaccuracy", "mistake"]))


# ----------------------------------------------------------------------------- stage lens: tuned lens + layer reading
def residuals(b, a):
    with torch.no_grad():
        o = hk.run(b, a, keep=("resid",))
    return [o.resid[(li, "post")] for li in range(L)]


if "lens" in STAGES:
    dev = sp["dev"][:2000]
    Rs = [[] for _ in range(L)]
    for i0 in range(0, len(dev), 200):
        for li, x in enumerate(residuals(*val.tensors(dev[i0:i0 + 200]))):
            Rs[li].append(x)
    Rs = [torch.cat(x) for x in Rs]
    with torch.no_grad():
        final = torch.log_softmax(hk.policy_from(Rs[-1]), -1)
    lens = []
    torch.manual_seed(0)
    for li in range(L - 1):
        A = torch.nn.Linear(hk.D, hk.D)
        torch.nn.init.eye_(A.weight)
        torch.nn.init.zeros_(A.bias)
        opt = torch.optim.Adam(A.parameters(), lr=1e-3)
        for step in range(600):
            bi = torch.randint(0, len(dev), (256,))
            lp = torch.log_softmax(hk.policy_from(A(Rs[li][bi])), -1)
            loss = F.kl_div(lp, final[bi], log_target=True, reduction="batchmean")
            opt.zero_grad()
            loss.backward()
            opt.step()
        lens.append(A.state_dict())
        log(f"lens layer {li + 1}: train KL {float(loss):.3f}")
    del Rs
    torch.save(lens, f"{cache}/tuned_lens.pt")

if "lens" in STAGES or "reply" in STAGES or "report" in STAGES:
    lens_sd = torch.load(f"{cache}/tuned_lens.pt")
    LENS = []
    for sd_ in lens_sd:
        A = torch.nn.Linear(hk.D, hk.D)
        A.load_state_dict(sd_)
        LENS.append(A.eval())


def layer_ranks(b, a, legal_lists, targets):
    """For each position: per layer, rank (1 = top) of the target move among legal moves under the tuned and the
    logit lens, and the top move per layer."""
    Rs = residuals(b, a)
    outr = []
    with torch.no_grad():
        pols = {"tuned": [hk.policy_from(LENS[li](Rs[li])) if li < L - 1 else hk.policy_from(Rs[li]) for li in range(L)],
                "logit": [hk.policy_from(Rs[li]) for li in range(L)]}
    for k, (lg, t) in enumerate(zip(legal_lists, targets)):
        rec = {}
        for kind, ps in pols.items():
            ranks, tops = [], []
            for li in range(L):
                sc = ps[li][k, lg]
                ranks.append(int((sc > sc[lg.index(t)]).sum()) + 1)
                tops.append(lg[int(sc.argmax())])
            rec[kind] = {"rank": ranks, "top": tops}
        outr.append(rec)
    return outr


if "lens" in STAGES:
    vrecs = load_("val_sf")
    pz = load_("puzzles")["recs"]
    # val: mistakes and a random sample of correct positions as control
    rng = np.random.default_rng(0)
    vm = [x for x in vrecs if x["class"] == "mistake"]
    vok = [x for x in vrecs if x["model"] == x["best"]]
    vok = [vok[j] for j in rng.choice(len(vok), size=min(len(vok), 1000), replace=False)]
    read = {}
    for name, group in [("val mistakes", vm), ("val correct (control)", vok)]:
        rr = []
        for i0 in range(0, len(group), 200):
            g = group[i0:i0 + 200]
            b, a = val.tensors([x["row"] for x in g])
            rr += layer_ranks(b, a, [list(val.legal(x["row"])) for x in g], [x["best"] for x in g])
        for x, r in zip(group, rr):
            x["layers"] = r
        read[name] = group
    for name, group in [("puzzle first-move failures", [x for x in pz if not x["first_ok"]]), ("puzzle first-move successes", [x for x in pz if x["first_ok"]][:1500])]:
        rr = []
        for i0 in range(0, len(group), 200):
            g = group[i0:i0 + 200]
            bds = [chess.Board(x["fen"]) for x in g]
            b, a, flips = enc(bds)
            lgl = [[i for i, _ in legal_idx(bd, f)] for bd, f in zip(bds, flips)]
            tg = [uci_to_idx(x["solution"], f) for x, f in zip(g, flips)]
            rr += layer_ranks(b, a, lgl, tg)
        for x, r in zip(group, rr):
            x["layers"] = r
        read[name] = group
    save("lens_read", read)
    log("lens reading done: " + ", ".join(f"{k} {len(v)}" for k, v in read.items()))

# ----------------------------------------------------------------------------- stage mcts: where search overturns the network
if "mcts" in STAGES:
    from pt.mcts import MCTSEngine
    vrecs = load_("val_sf")
    pz = load_("puzzles")["recs"]
    rng = np.random.default_rng(1)
    vsel = [vrecs[j] for j in rng.choice(len(vrecs), size=N_MCTS, replace=False)]
    psel = [pz[j] for j in rng.choice(len(pz), size=N_MCTS, replace=False)]
    eng = MCTSEngine(hk.m, sims=128, batch=512)
    t = time.time()
    vb = [board_of(val.boards[x["row"]], val.aux[x["row"]]) for x in vsel]
    vm = eng.best_moves(vb)
    log(f"mcts val {N_MCTS} in {time.time() - t:.0f}s")
    pm = eng.best_moves([chess.Board(x["fen"]) for x in psel])
    log(f"mcts puzzles {N_MCTS} in {time.time() - t:.0f}s")
    save("mcts", {"val": [(x["row"], idx_of(m)) for x, m in zip(vsel, vm)], "puzzles": [(x["id"], m.uci()) for x, m in zip(psel, pm)]})

# ----------------------------------------------------------------------------- stage reply: the opponent's reply
if "reply" in STAGES:
    vrecs = load_("val_sf")
    pz = load_("puzzles")["recs"]
    es = open_engines()
    rep = {}
    # positions after the model's own mistake: the opponent to move
    vm = [x for x in vrecs if x["class"] == "mistake"]
    ctrl = [x for x in vrecs if x["model"] == x["best"]][: len(vm)]
    pf = [x for x in pz if not x["first_ok"]]
    for name, group, kind in [("val mistakes", vm, "val"), ("val correct moves (control)", ctrl, "val"), ("puzzle first-move failures", pf, "puz")]:
        fens = []
        for x in group:
            bd = board_of(val.boards[x["row"]], val.aux[x["row"]]) if kind == "val" else chess.Board(x["fen"])
            mv = chess.Move.from_uci(uci_of(x["model"]) if kind == "val" else x["model"])
            pc = bd.piece_at(mv.from_square)
            if pc and pc.piece_type == chess.PAWN and chess.square_rank(mv.to_square) in (0, 7):
                mv.promotion = chess.QUEEN
            bd.push(mv)
            fens.append(bd.fen())
        keep = [k for k, f in enumerate(fens) if not chess.Board(f).is_game_over()]
        fens = [fens[k] for k in keep]
        group = [group[k] for k in keep]
        sfb = sf_best(es, fens)
        # Stockfish's value of the child for the side to move there (the opponent), via the reply
        wps = sf_child_wp(es, [(f, m) for f, m in zip(fens, sfb)])
        bds = [chess.Board(f) for f in fens]
        b, a, flips = enc(bds)
        with torch.no_grad():
            pol, vv = hk.batched(b, a, bs=200)
        found, rank, vmodel = [], [], []
        for k, bd in enumerate(bds):
            lg = legal_idx(bd, flips[k])
            idxs = [i for i, _ in lg]
            sc = pol[k, idxs]
            ti = uci_to_idx(sfb[k], flips[k])
            r_ = int((sc > sc[idxs.index(ti)]).sum()) + 1 if ti in idxs else 99
            found.append(r_ == 1)
            rank.append(r_)
            vmodel.append(float(torch.sigmoid(vv[k])))
        rep[name] = {"n": len(fens), "network as opponent finds Stockfish's reply (top-1)": float(np.mean(found)),
                     "reply in network's top 3": float(np.mean(np.array(rank) <= 3)),
                     "opponent's win prob after the move, Stockfish": float(np.mean(wps)),
                     "opponent's win prob after the move, network value head": float(np.mean(vmodel)),
                     "value head error (network - Stockfish), mean": float(np.mean(np.array(vmodel) - np.array(wps))),
                     "share where value head sees the opponent clearly better (>0.6) when Stockfish does": float(np.mean([vm_ > 0.6 for vm_, w in zip(vmodel, wps) if w > 0.6])) if any(w > 0.6 for w in wps) else None}
        log(name, rep[name])
    # one-ply value lookahead (top 5) on the mistakes: does it fix them?
    eng = Engine(hk.m, lookahead=5)
    bds = [board_of(val.boards[x["row"]], val.aux[x["row"]]) for x in vm]
    la = eng.best_moves(bds)
    fixed = [idx_of(m) == x["best"] or (not math.isnan(val.q[x["row"]][list(val.legal(x["row"])).index(idx_of(m))]) and val.q[x["row"]][list(val.legal(x["row"])).index(idx_of(m))] >= x.get("sf_wp_best", x["q_best"]) - 0.1)
             if idx_of(m) in list(val.legal(x["row"])) else False for x, m in zip(vm, la)]
    changed = [idx_of(m) != x["model"] for x, m in zip(vm, la)]
    rep["top-5 one-ply lookahead on val mistakes"] = {"changes the move": float(np.mean(changed)), "plays Stockfish's best or a move known within 10 points": float(np.mean(fixed))}
    save("reply", rep)
    for e in es:
        e.quit()
    log("reply done")
