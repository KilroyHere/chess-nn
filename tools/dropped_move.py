"""What drops a move the network had found? (A10; CPU)

    PYTHONPATH=. python tools/dropped_move.py weights/n9_full_ema experiments/interp/dropped_n9 [lens cache]

Data: DeepMind puzzles, first move to find (experiments/interp/mistakes_n9_puzzles.csv, A3). Failures whose
solution R was the tuned lens's top move at some layer before the last ("dropped"), the other failures
("never top"), and successes. Puzzle split: 'dev' to choose components, 'test' to verify them.

  drop layers   for dropped failures: the last layer at which R is top before it loses that place for good
  attribution   attribution patching (first-order estimate of mean ablation) for every head and every MLP:
                d_c = grad_{out_c} LD . (mean_c - out_c), summed over squares, where LD = logit(R) - logit(W)
                and W is the move the network plays. d_c > 0: removing component c would favour R over W.
                The same on successes with W = the network's runner-up (there d_c > 0 would *hurt* the right
                move). Means are over 1,000 'dev' validation positions (tools/hooked.head_means; MLP output
                means likewise).
  verification  components ranked by mean d_c on 'dev' dropped failures; exact mean ablation of the top 1, 3,
                5, 10 on 'test' dropped failures (share now playing R), 'test' never-top failures, 'test'
                successes (share broken), and 1,000 validation positions (agreement with Stockfish)
  squares       for the top components, d_c split by square: R's to-square, W's to-square, R's/W's from-square,
                other squares
"""

import csv
import json
import sys

import chess
import numpy as np
import torch

from pawn.board import encode_fen, uci_to_idx
from pt.engine import legal_moves
from tools.hooked import Hooked, Val, score, splits

torch.set_num_threads(4)
src, out = sys.argv[1], sys.argv[2]
CAT = "experiments/interp/mistakes_n9_puzzles.csv"
hk = Hooked(src)
L, H, D, HD = hk.L, hk.H, hk.D, hk.HD
val = Val()
sp = splits(len(val))
BS = 50
log = lambda *a: print(*a, flush=True)

rows = list(csv.DictReader(open(CAT)))
for r in rows:
    r["ranks"] = [int(x) for x in r["tuned_lens_rank_of_solution_by_layer"].split()] if r["tuned_lens_rank_of_solution_by_layer"] else None
fails = [r for r in rows if r["first_move_ok"] == "0" and r["ranks"]]
dropped = [r for r in fails if any(x == 1 for x in r["ranks"][:-1])]
never = [r for r in fails if not any(x == 1 for x in r["ranks"][:-1])]
succ = [r for r in rows if r["first_move_ok"] == "1" and r["ranks"]]
pick = lambda g, s: [r for r in g if r["split"] == s]
res = {"model": src, "counts": {"dropped": len(dropped), "never top": len(never), "successes": len(succ)}}

# ---- drop layers
drop_layer = []
for r in dropped:
    rk = r["ranks"]
    last_top = max(i for i, x in enumerate(rk[:-1]) if x == 1)  # 0-based layer index
    drop_layer.append(last_top + 1)
res["drop layer (last layer with R on top, 1-based)"] = {str(l): int(np.sum(np.array(drop_layer) == l)) for l in range(1, L)}
res["peak layer median"] = float(np.median(drop_layer))
log("drop layers", res["drop layer (last layer with R on top, 1-based)"])


def tens(group, kind):
    """-> boards, aux, list of legal idx lists, R idx, W idx (W = played move for failures, runner-up for successes)"""
    bds = [chess.Board(r["fen"]) for r in group]
    e = [encode_fen(bd.fen()) for bd in bds]
    b = torch.tensor(np.stack([x[0] for x in e]).astype(np.int64))
    a = torch.tensor(np.array([(x[1], x[2]) for x in e], dtype=np.int64))
    lgl = [[i for i, _ in legal_moves(bd, x[3])] for bd, x in zip(bds, e)]
    R = [uci_to_idx(r["solution_first_move"], x[3]) for r, x in zip(group, e)]
    with torch.no_grad():
        pol = hk.batched(b, a)[0]
    W = []
    for k, lg in enumerate(lgl):
        order = [lg[j] for j in torch.argsort(-pol[k, lg]).tolist()]
        if kind == "fail":
            W.append(order[0])
        else:
            W.append(order[1] if len(order) > 1 else order[0])
    keep = [k for k in range(len(group)) if R[k] in lgl[k] and R[k] != W[k]]
    sel = lambda xs: [xs[k] for k in keep]
    return b[keep], a[keep], sel(lgl), torch.tensor(sel(R)), torch.tensor(sel(W))


# ---- component means
head_mean = hk.head_means(*val.tensors(sp["dev"][:1000]))
mlp_mean = torch.zeros(L, D, dtype=torch.float64)
n = 0
with torch.no_grad():
    for i in range(0, 1000, 100):
        o = hk.run(*val.tensors(sp["dev"][i:i + 100]), keep=("mlp_out",))
        for li in range(L):
            mlp_mean[li] += o.mlp_out[li].double().sum((0, 1))
        n += 100 * 64
mlp_mean = (mlp_mean / n).float()
COMPS = [("head", li, h) for li in range(L) for h in range(H)] + [("mlp", li, None) for li in range(L)]
name = lambda c: f"L{c[1] + 1}.{c[2] + 1}" if c[0] == "head" else f"L{c[1] + 1} MLP"


def attribution(b, a, R, W, by_square=False):
    """(N, n_comps) first-order effect of mean-ablating each component on LD = logit(R) - logit(W);
    with by_square also (N, n_comps, 64)."""
    outs, outs_sq = [], []
    for i in range(0, len(b), BS):
        o = hk.run(b[i:i + BS], a[i:i + BS], track_grad=True)
        ar = torch.arange(len(o.pol))
        ld = o.pol[ar, R[i:i + BS]] - o.pol[ar, W[i:i + BS]]
        ld.sum().backward()
        cols, cols_sq = [], []
        for kind, li, h in COMPS:
            if kind == "head":
                act, g = o.heads[li][:, h], o.heads[li].grad[:, h]
                delta = head_mean[(li, h)][None, None] - act
            else:
                act, g = o.mlp_out[li], o.mlp_out[li].grad
                delta = mlp_mean[li][None, None] - act
            per_sq = (g * delta).sum(-1).detach()  # (B, 64)
            cols.append(per_sq.sum(1))
            if by_square:
                cols_sq.append(per_sq)
        outs.append(torch.stack(cols, 1))
        if by_square:
            outs_sq.append(torch.stack(cols_sq, 1))
    return (torch.cat(outs), torch.cat(outs_sq)) if by_square else torch.cat(outs)


groups = {}
for gname, g, kind in [("dropped", dropped, "fail"), ("never top", never, "fail"), ("successes", succ, "succ")]:
    for s in ("dev", "test"):
        groups[(gname, s)] = tens(pick(g, s), kind)
        log(gname, s, len(groups[(gname, s)][0]))

attr = {}
for key in [("dropped", "dev"), ("never top", "dev"), ("successes", "dev")]:
    b, a, lgl, R, W = groups[key]
    if key == ("dropped", "dev"):
        A, Asq = attribution(b, a, R, W, by_square=True)
    else:
        A = attribution(b, a, R, W)
    attr[key] = A
    log("attribution", key, A.shape)

mA = attr[("dropped", "dev")].mean(0)
order = torch.argsort(-mA).tolist()
res["top components on dev dropped failures (mean d, + = removing it favours the solution)"] = [
    {"component": name(COMPS[c]), "dropped": float(mA[c]), "never top": float(attr[("never top", "dev")].mean(0)[c]),
     "successes (+ = removing it would hurt the right move)": float(attr[("successes", "dev")].mean(0)[c]),
     "share of dropped positions with d > 0": float((attr[("dropped", "dev")][:, c] > 0).float().mean())} for c in order[:15]]
res["most protective components on dev dropped failures (most negative d)"] = [
    {"component": name(COMPS[c]), "dropped": float(mA[c])} for c in order[::-1][:8]]
res["attribution by layer (sum over that layer's heads | its MLP), dev dropped failures"] = [
    {"layer": li + 1, "heads": float(sum(mA[COMPS.index(("head", li, h))] for h in range(H))), "mlp": float(mA[COMPS.index(("mlp", li, None))])} for li in range(L)]
log(json.dumps(res["top components on dev dropped failures (mean d, + = removing it favours the solution)"][:10], indent=0))

# squares for the top 5
b, a, lgl, R, W = groups[("dropped", "dev")]
ar = torch.arange(len(R))
grp_masks = {}
taken = torch.zeros(len(R), 64, dtype=torch.bool)
for gname, sqs in [("R to-square", R % 64), ("W to-square", W % 64), ("R from-square", R // 64), ("W from-square", W // 64)]:
    m_ = torch.zeros(len(R), 64, dtype=torch.bool)
    m_[ar, sqs] = True
    m_ &= ~taken
    taken |= m_
    grp_masks[gname] = m_
grp_masks["other squares"] = ~taken
res["top components by square"] = {name(COMPS[c]): {g: float((Asq[:, c] * m_).sum(1).mean()) for g, m_ in grp_masks.items()} for c in order[:5]}


# ---- exact verification on test
def patches(comps):
    hp, mp = {}, {}
    for c in comps:
        kind, li, h = COMPS[c]
        if kind == "head":
            hp[(li, h)] = head_mean[(li, h)]
        else:
            mp[li] = mlp_mean[li]
    return {"head_patch": hp, "mlp_patch": mp}


def plays_R(key, kw):
    b, a, lgl, R, W = groups[key]
    with torch.no_grad():
        pol = hk.batched(b, a, **kw)[0]
    return float(np.mean([lg[int(pol[k, lg].argmax())] == int(R[k]) for k, lg in enumerate(lgl)]))


vrows = sp["test"][:1000]
vb, va = val.tensors(vrows)
vmask, vtgt = val.masks(vrows)
ver = []
for k in (0, 1, 3, 5, 10):
    kw = patches(order[:k]) if k else {}
    with torch.no_grad():
        vp = hk.batched(vb, va, **kw)[0]
    e = {"ablated": [name(COMPS[c]) for c in order[:k]],
         "test dropped failures now right": plays_R(("dropped", "test"), kw),
         "test never-top failures now right": plays_R(("never top", "test"), kw),
         "test successes still right": plays_R(("successes", "test"), kw),
         "validation agreement with Stockfish": score(vp, vmask, vtgt)[0]}
    ver.append(e)
    log("top", k, {kk: v for kk, v in e.items() if kk != "ablated"})
# random control: 5 random components (excluding layer 1, whose heads are infrastructure, A2)
rng = np.random.default_rng(0)
pool = [c for c in range(len(COMPS)) if COMPS[c][1] > 0]
rc = []
for t in range(5):
    pickc = list(rng.choice(pool, size=5, replace=False))
    kw = patches(pickc)
    rc.append({"ablated": [name(COMPS[c]) for c in pickc], "test dropped failures now right": plays_R(("dropped", "test"), kw),
               "test successes still right": plays_R(("successes", "test"), kw)})
res["verification (exact mean ablation, chosen on dev, scored on test)"] = ver
res["random control: 5 random components outside layer 1"] = rc
log("random control", [(x["test dropped failures now right"], x["test successes still right"]) for x in rc])
res["test group sizes"] = {f"{g} {s}": len(groups[(g, s)][0]) for (g, s) in groups}
json.dump(res, open(out + ".json", "w"), indent=1)
log("wrote", out + ".json")
