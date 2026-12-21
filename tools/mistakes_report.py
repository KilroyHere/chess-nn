"""Tables for A3 from the caches of tools/mistakes.py, plus the reusable catalogue files.

    PYTHONPATH=. python tools/mistakes_report.py <cache dir of tools/mistakes.py> experiments/interp/mistakes_n9

Writes <out>.json (all tables) and the catalogues <out>_val.csv, <out>_puzzles.csv (one row per position, with
split, move, class and the layer reading where available) for reuse in Phase B.
"""

import csv
import json
import math
import pickle
import sys
from collections import defaultdict

import chess
import numpy as np

from tools.hooked import PIECE_VAL, Val, board_of, uci_of

cache, out = sys.argv[1], sys.argv[2]
ld = lambda n: pickle.load(open(f"{cache}/{n}.pkl", "rb"))
val = Val()
res = {}

# ------------------------------------------------------------------ val catalogue
vrecs = ld("val_sf")
cls = defaultdict(int)
for x in vrecs:
    cls[x["class"]] += 1
res["val"] = {"positions": len(vrecs), "agreement with Stockfish's best": float(np.mean([x["model"] == x["best"] for x in vrecs])),
              "class shares": {k: v / len(vrecs) for k, v in cls.items()},
              "loss source": {s: float(np.mean([x["loss_source"] == s for x in vrecs])) for s in set(x["loss_source"] for x in vrecs)}}


def phase(i):
    heavy = sum(abs(float(PIECE_VAL[p])) for p in val.boards[i] if p not in (0, 1, 6, 7, 12))
    return "endgame" if heavy <= 13 else "opening/middlegame"


def kind(i, mv):
    bd = board_of(val.boards[i], val.aux[i])
    m = chess.Move(mv // 64, mv % 64)
    pc = bd.piece_at(m.from_square)
    if pc and pc.piece_type == chess.PAWN and chess.square_rank(m.to_square) == 7:
        m.promotion = chess.QUEEN
    if m not in bd.legal_moves:
        return "other"
    if bd.gives_check(m):
        return "check"
    return "capture" if bd.is_capture(m) else "quiet"


by = defaultdict(lambda: defaultdict(list))
for x in vrecs:
    i = x["row"]
    by["phase"][phase(i)].append(x["class"] == "mistake")
    by["Stockfish's best move is a"][kind(i, x["best"])].append(x["class"] == "mistake")
    by["the model's move is a"][kind(i, x["model"])].append(x["class"] == "mistake")
    by["in check"]["yes" if board_of(val.boards[i], val.aux[i]).is_check() else "no"].append(x["class"] == "mistake")
    v = x["q_best"] if not math.isnan(x["q_best"]) else val.value[i]
    band = "winning (>0.8)" if v > 0.8 else ("losing (<0.2)" if v < 0.2 else "balanced (0.2-0.8)")
    by["Stockfish's evaluation"][band].append(x["class"] == "mistake")
res["val_mistake_rate_by"] = {k: {kk: {"mistake rate": float(np.mean(vv)), "n": len(vv)} for kk, vv in v.items()} for k, v in by.items()}

# ------------------------------------------------------------------ puzzles
pz = ld("puzzles")
precs = pz["recs"]
res["puzzles"] = {"solved (DeepMind protocol)": pz["accuracy"], "first move right": float(np.mean([x["first_ok"] for x in precs])),
                  "by rating": {k: {"solved": v[0], "n": v[1]} for k, v in pz["bands"].items()}}
th = defaultdict(list)
for x in precs:
    for t in x["themes"]:
        th[t].append(not x["first_ok"])
rating = {x["id"]: x["rating"] for x in precs}
res["puzzles"]["first-move failure by theme (n >= 100)"] = {t: {"failure rate": float(np.mean(v)), "n": len(v),
                                                                "mean rating": float(np.mean([x["rating"] for x in precs if t in x["themes"]]))}
                                                            for t, v in sorted(th.items(), key=lambda kv: -np.mean(kv[1])) if len(v) >= 100}
# Dubray-style split, fixed before looking: motifs visible on the board now vs motifs that need a move's consequence
VISIBLE = {"hangingPiece", "mateIn1", "capturingDefender", "trappedPiece"}
CONSEQ = {"defensiveMove", "quietMove", "zugzwang", "intermezzo", "deflection", "attraction", "clearance", "interference", "xRayAttack"}
bands = [(0, 1200), (1200, 1600), (1600, 2000), (2000, 2400), (2400, 3500)]
grp = {}
for name, S in [("visible on the board (hangingPiece, mateIn1, capturingDefender, trappedPiece)", VISIBLE),
                ("needs a move's consequence (defensiveMove, quietMove, zugzwang, intermezzo, deflection, attraction, clearance, interference, xRayAttack)", CONSEQ)]:
    sel = [x for x in precs if set(x["themes"]) & S and not (set(x["themes"]) & (VISIBLE if S is CONSEQ else CONSEQ))]
    grp[name] = {"n": len(sel), "first-move failure": float(np.mean([not x["first_ok"] for x in sel])),
                 "by rating band": {f"{lo}-{hi}": {"failure": float(np.mean([not x["first_ok"] for x in sel if lo <= x["rating"] < hi])) if any(lo <= x["rating"] < hi for x in sel) else None,
                                                   "n": sum(lo <= x["rating"] < hi for x in sel)} for lo, hi in bands}}
res["puzzles"]["visible vs consequence (rating-banded)"] = grp

# ------------------------------------------------------------------ layer reading
read = ld("lens_read")
lr = {}
for name, group in read.items():
    if not group:
        continue
    L = len(group[0]["layers"]["tuned"]["rank"])
    out_g = {"n": len(group)}
    for lens in ["tuned", "logit"]:
        found_any, found_mid, never3, first_top, alt_rate = [], [], [], [], []
        stable = []
        for x in group:
            rk = x["layers"][lens]["rank"]
            tops = x["layers"][lens]["top"]
            final_top = tops[-1]
            tgt_top = [r == 1 for r in rk]
            found_any.append(any(tgt_top[:-1]))
            found_mid.append(any(tgt_top[: L - 1]) and not tgt_top[-1])
            never3.append(all(r > 3 for r in rk))
            first_top.append(next((li + 1 for li, t in enumerate(tgt_top) if t), None))
            # stabilisation: first layer from which the final top move stays top
            s = L
            for li in range(L - 1, -1, -1):
                if tops[li] == final_top:
                    s = li + 1
                else:
                    break
            stable.append(s)
            # base rate: distinct intermediate top moves that are neither the final move nor the target
            legal_n = (len(val.legal(x["row"])) if "row" in x else 30)
            alts = {t for t in tops[:-1] if t != final_top}
            tgt = x.get("best") if "row" in x else None
            alts.discard(tgt)
            alt_rate.append(len(alts) / max(legal_n - 2, 1))
        out_g[lens] = {"target top-1 at some layer before the last": float(np.mean(found_any)),
                       "found then discarded (top-1 at a middle layer, not at the end)": float(np.mean(found_mid)),
                       "never in the top 3 at any layer": float(np.mean(never3)),
                       "base rate: a given other legal move is top-1 at some middle layer": float(np.mean(alt_rate)),
                       "layer where the final move becomes top and stays (median)": float(np.median(stable)),
                       "median best rank of the target over layers": float(np.median([min(x["layers"][lens]["rank"]) for x in group]))}
    lr[name] = out_g
res["layer_reading"] = lr

# ------------------------------------------------------------------ MCTS overturns
try:
    mc = ld("mcts")
    vmap = {x["row"]: x for x in vrecs}
    ov = [(vmap[r], m) for r, m in mc["val"]]
    over = [(x, m) for x, m in ov if m != x["model"]]
    good = []
    for x, m in over:
        lg = list(val.legal(x["row"]))
        q = val.q[x["row"]][lg.index(m)] if m in lg else float("nan")
        good.append(m == x["best"] or (not math.isnan(q) and q >= (x["q_best"] if not math.isnan(x["q_best"]) else 1) - 0.03))
    res["mcts_128"] = {"val positions": len(ov), "search overturns the one-pass move": len(over) / len(ov),
                       "when overturned, the search move is Stockfish's best or within 3 points (lower bound: moves outside the stored lines count as unknown)": float(np.mean(good)) if good else None,
                       "one-pass mistake rate on these positions": float(np.mean([x["class"] == "mistake" for x, _ in ov])),
                       "share of one-pass mistakes the search overturns": float(np.mean([m != x["model"] for x, m in ov if x["class"] == "mistake"])) if any(x["class"] == "mistake" for x, _ in ov) else None}
    pmap = {x["id"]: x for x in precs}
    pov = [(pmap[i], m) for i, m in mc["puzzles"]]
    res["mcts_128"]["puzzles"] = {"n": len(pov), "one-pass first move right": float(np.mean([x["first_ok"] for x, _ in pov])),
                                  "search first move right": float(np.mean([m[:4] == x["solution"][:4] for x, m in pov])),
                                  "search overturns": float(np.mean([m[:4] != x["model"][:4] for x, m in pov]))}
except FileNotFoundError:
    res["mcts_128"] = "not run"
try:
    res["reply"] = ld("reply")
except FileNotFoundError:
    res["reply"] = "not run"

json.dump(res, open(out + ".json", "w"), indent=1)

# ------------------------------------------------------------------ catalogues
lens_by_row = {x["row"]: x["layers"] for g in ("val mistakes", "val correct (control)") for x in read.get(g, [])}
with open(out + "_val.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["val_row", "split", "fen_side_to_move_as_white", "model_move", "stockfish_best", "loss", "class", "loss_source",
                "tuned_lens_rank_of_best_by_layer"])
    for x in vrecs:
        lyr = lens_by_row.get(x["row"])
        w.writerow([x["row"], "test", board_of(val.boards[x["row"]], val.aux[x["row"]]).fen(), uci_of(x["model"]), uci_of(x["best"]),
                    f"{x['loss']:.4f}", x["class"], x["loss_source"], " ".join(map(str, lyr["tuned"]["rank"])) if lyr else ""])
lens_by_id = {x["id"]: x["layers"] for g in ("puzzle first-move failures", "puzzle first-move successes") for x in read.get(g, [])}
with open(out + "_puzzles.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["puzzle_id", "split", "rating", "themes", "fen", "solution_first_move", "model_move", "first_move_ok", "solved_full_line",
                "p_solution", "rank_solution", "tuned_lens_rank_of_solution_by_layer"])
    for x in precs:
        lyr = lens_by_id.get(x["id"])
        w.writerow([x["id"], x["split"], x["rating"], " ".join(x["themes"]), x["fen"], x["solution"], x["model"], int(x["first_ok"]), int(x["solved"]),
                    f"{x['p_solution']:.4f}", x["rank_solution"], " ".join(map(str, lyr["tuned"]["rank"])) if lyr else ""])
print(json.dumps({k: v for k, v in res.items() if k in ("val", "layer_reading", "mcts_128", "reply")}, indent=1)[:6000])
