"""A11 follow-up: two controls for the look-ahead result (CPU).

    PYTHONPATH=. python tools/lookahead_followup.py weights/n9_full_ema experiments/interp/lookahead_followup_n9

1. A genuinely random network. pt/model.py initialises every block's output projections (attention proj and
   MLP down) to zero, so a freshly initialised model passes the embedding through unchanged; the "random-init"
   baseline of tools/lookahead_probe.py therefore equals the embedding. Here proj and down get PyTorch's
   default Linear initialisation too, and the same probes are trained on every layer.
2. What is on the follow-up square now? The main target ("M3 to, a new square") split by the square's current
   content: empty, an opponent piece, an own piece. A square that holds the piece our follow-up will capture is
   relevant to the present board; an empty square is not, so effects there are harder to explain without some
   look-ahead. Probe accuracy (probe trained on all dev items, scored per subset) and the causal
   lookup-ablation (target vs matched control) per subset.
"""

import csv
import json
import math
import sys

import chess
import numpy as np
import torch
import torch.nn.functional as F

from pawn.board import encode_fen, uci_to_idx
from pt.engine import legal_moves
from pt.model import Config, Pawn
from tools.hooked import Hooked, Val, splits

torch.set_num_threads(4)
torch.manual_seed(0)
src, out = sys.argv[1], sys.argv[2]
hk = Hooked(src)
L, D = hk.L, hk.D
log = lambda *a: print(*a, flush=True)

lines = {r["PuzzleId"]: r["Moves"].split() for r in csv.DictReader(open("data/puzzles.csv"))}
items = []
for r in csv.DictReader(open("experiments/interp/mistakes_n9_puzzles.csv")):
    mv = lines[r["puzzle_id"]]
    if r["first_move_ok"] != "1" or len(mv) < 4:
        continue
    bd = chess.Board(r["fen"])
    b, c, e, flip = encode_fen(bd.fen())
    sq = lambda u: (uci_to_idx(u, flip) // 64, uci_to_idx(u, flip) % 64)
    (f1, t1), (f2, t2), (f3, t3) = sq(mv[1]), sq(mv[2]), sq(mv[3])
    if t3 in (f1, t1, f2, t2):
        continue  # the main target only: a new square
    content = "empty" if b[t3] == 0 else ("opponent piece" if b[t3] >= 7 else "own piece")
    items.append({"split": r["split"], "fen": bd.fen(), "board": b.astype(np.int64), "aux": (c, e), "flip": flip,
                  "M1": uci_to_idx(mv[1], flip), "t3": t3, "content": content, "avoid": {f1, t1, f2, t2, f3, t3}})
dev = [x for x in items if x["split"] == "dev"][:1500]
test = [x for x in items if x["split"] == "test"][:1000]
res = {"model": src, "dev": len(dev), "test": len(test),
       "test items by content of the follow-up square": {k: sum(x["content"] == k for x in test) for k in ("empty", "opponent piece", "own piece")}}
log(res)


def tensors(group):
    return torch.tensor(np.stack([x["board"] for x in group])), torch.tensor(np.array([x["aux"] for x in group], dtype=np.int64))


def residuals(h, group):
    R = None
    with torch.no_grad():
        for i in range(0, len(group), 100):
            b, a = tensors(group[i:i + 100])
            o = h.run(b, a, keep=("resid",))
            xs = [o.resid["emb"]] + [o.resid[(li, "post")] for li in range(h.L)]
            R = [[x] for x in xs] if R is None else [r + [x] for r, x in zip(R, xs)]
    return [torch.cat(r) for r in R]


def probe(Xtr, ytr, Xte, steps=400):
    mu, sd = Xtr.reshape(-1, Xtr.shape[-1]).mean(0), Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    w = torch.zeros(Xtr.shape[-1], requires_grad=True)
    bsq = torch.zeros(64, requires_grad=True)
    opt = torch.optim.Adam([w, bsq], lr=0.02)
    for _ in range(steps):
        loss = F.cross_entropy(bsq[None] + Xtr @ w, ytr) + 1e-3 * (w ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return (bsq[None] + Xte @ w).argmax(1)


ytr = torch.tensor([x["t3"] for x in dev])
yte = torch.tensor([x["t3"] for x in test])
groups = {k: torch.tensor([x["content"] == k for x in test]) for k in ("empty", "opponent piece", "own piece")}
groups["all"] = torch.ones(len(test), dtype=torch.bool)

Rd, Rt = residuals(hk, dev), residuals(hk, test)
acc = {k: [] for k in groups}
for li in range(L + 1):
    pred = probe(Rd[li].float(), ytr, Rt[li].float())
    for k, m in groups.items():
        acc[k].append(float((pred[m] == yte[m]).float().mean()))
res["trained network: probe top-1 by stage (emb, L1..) and content"] = acc
log("trained", {k: [round(x, 2) for x in v] for k, v in acc.items()})
del Rd, Rt

# genuinely random network
rnd = Hooked.__new__(Hooked)
torch.manual_seed(321)
cfg = hk.cfg
rnd.m = Pawn(Config(**{k: getattr(cfg, k) for k in cfg.__dataclass_fields__})).eval()
for blk in rnd.m.blocks:
    blk.proj.reset_parameters()
    blk.down.reset_parameters()
for p_ in rnd.m.parameters():
    p_.requires_grad_(False)
rnd.cfg, rnd.L, rnd.H, rnd.D, rnd.HD, rnd.name = cfg, hk.L, hk.H, hk.D, hk.HD, "random"
rnd.geom = (rnd.m.g_orth, rnd.m.g_diag, rnd.m.g_knight, rnd.m.g_king, rnd.m.g_pup, rnd.m.g_pdown, rnd.m.g_between)
Rd, Rt = residuals(rnd, dev), residuals(rnd, test)
racc = {k: [] for k in groups}
for li in range(L + 1):
    pred = probe(Rd[li].float(), ytr, Rt[li].float())
    for k, m in groups.items():
        racc[k].append(float((pred[m] == yte[m]).float().mean()))
res["random network (non-zero output projections): probe top-1 by stage"] = racc
log("random", {k: [round(x, 2) for x in v] for k, v in racc.items()})
del Rd, Rt

# causal, by content
val = Val()
vdev = splits(len(val))["dev"][:1000]
Smean = torch.zeros(L, 64, 13, D, dtype=torch.float64)
C = torch.zeros(64, 13, dtype=torch.float64)
with torch.no_grad():
    for i in range(0, len(vdev), 100):
        b, a = val.tensors(vdev[i:i + 100])
        o = hk.run(b, a, keep=("resid",))
        oh = F.one_hot(b, 13).double()
        C += oh.sum(0)
        for li in range(L):
            Smean[li] += torch.einsum("bsd,bsc->scd", o.resid[(li, "post")].double(), oh)
sqm = Smean.sum(2) / C.sum(1)[None, :, None]
lookup = torch.where(C[None, :, :, None] > 0, Smean / C[None, :, :, None].clamp_min(1), sqm[:, :, None]).float()
rng = np.random.default_rng(11)
ct = test[:600]
ctrl = []
for x in ct:
    same = [s for s in range(64) if s not in x["avoid"] and x["board"][s] == x["board"][x["t3"]]]
    ctrl.append(int(rng.choice(same)) if same else None)
keep = [k for k, c in enumerate(ctrl) if c is not None]
ct = [ct[k] for k in keep]
ctrl = [ctrl[k] for k in keep]
cb, ca = tensors(ct)
legal = [[i for i, _ in legal_moves(chess.Board(x["fen"]), x["flip"])] for x in ct]
M1 = [x["M1"] for x in ct]
tsq, csq = torch.tensor([x["t3"] for x in ct]), torch.tensor(ctrl)


def lp(pol):
    return torch.stack([torch.log_softmax(pol[k, lg], 0)[lg.index(M1[k])] for k, lg in enumerate(legal)])


with torch.no_grad():
    b0 = lp(hk.batched(cb, ca)[0])
cont = np.array([x["content"] for x in ct])
causal = {k: [] for k in ("empty", "opponent piece", "own piece", "all")}
for li in range(L):
    def make(sqs, li=li):
        def fn(x):
            ar = torch.arange(x.shape[0])
            x = x.clone()
            x[ar, sqs[ar0:ar0 + x.shape[0]]] = lookup[li][sqs[ar0:ar0 + x.shape[0]], cb[ar0:ar0 + x.shape[0]][ar, sqs[ar0:ar0 + x.shape[0]]]]
            return x
        return fn
    dt, dc = [], []
    with torch.no_grad():
        for ar0 in range(0, len(ct), 100):
            sl = slice(ar0, ar0 + 100)
            pt_ = hk.run(cb[sl], ca[sl], resid_patch={(li, "post"): make(tsq)}).pol
            pc_ = hk.run(cb[sl], ca[sl], resid_patch={(li, "post"): make(csq)}).pol
            dt.append(pt_)
            dc.append(pc_)
    lt, lc = lp(torch.cat(dt)), lp(torch.cat(dc))
    for k in causal:
        m = np.ones(len(ct), bool) if k == "all" else (cont == k)
        if m.sum() == 0:
            continue
        mt = torch.tensor(m)
        causal[k].append({"after layer": li + 1, "n": int(m.sum()), "target drop": float((b0 - lt)[mt].mean()), "control drop": float((b0 - lc)[mt].mean()),
                          "share target > control": float(((b0 - lt) > (b0 - lc))[mt].float().mean())})
    log(f"L{li + 1} " + " | ".join(f"{k}: {causal[k][-1]['target drop']:.2f}/{causal[k][-1]['control drop']:.2f}" for k in causal if causal[k]))
res["causal by content of the follow-up square (lookup-ablation; drop in log p(M1))"] = causal
json.dump(res, open(out + ".json", "w"), indent=1)
log("wrote", out + ".json")
