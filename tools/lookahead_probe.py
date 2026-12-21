"""Look-ahead test (A11): when choosing its first move, does the network represent the opponent's reply and its
own next move? Probes and causal ablations in the style of Jenner et al. (2024). CPU.

    PYTHONPATH=. python tools/lookahead_probe.py weights/n9_full_ema experiments/interp/lookahead_n9

Data: DeepMind puzzles whose solution has at least three moves after the setup move (M1 ours, M2 the
opponent's reply, M3 ours) and whose first move the model finds (experiments/interp/mistakes_n9_puzzles.csv
for split and result, data/puzzles.csv for the line). Puzzle 'dev' split trains probes, 'test' scores them.
Squares are in the side-to-move frame (as the network sees them).

Targets (one of 64 squares per position):
  M1 to                 sanity: the move being chosen
  M2 from / M2 to       the opponent's reply; "M2 to, not a recapture" excludes M2 to == M1 to
  M3 to                 our follow-up; "M3 to, new square" excludes M3 to in {M1 from, M1 to, M2 from, M2 to}
                        (the main look-ahead target, as in Jenner et al.)
Probes: per layer, a linear score per square (w . standardised residual + a per-square bias), softmax over the
64 squares, trained with cross-entropy; top-1 and top-3 accuracy on test puzzles.
Baselines: square bias only (the prior); a probe on hand-built board features per square (piece one-hot,
counts of each of the 10 told relations from and to the square); the same probes on a randomly initialised
network of the same architecture (best layer).
Causal: on test puzzles, replace the residual at a square after layer l with its mean for that square and
the piece on it (from 1,000 validation 'dev' positions): the change in the log probability of M1 when this is
done at the target square, against a matched control square (a random other square holding the same kind of
piece or empty, not any of the solution squares).
"""

import csv
import json
import sys

import chess
import numpy as np
import torch
import torch.nn.functional as F

from pawn.board import encode_fen, uci_to_idx
from pt.engine import legal_moves
from pt.model import Config, Pawn
from pt.relations import relations
from tools.hooked import Hooked, Val, splits

torch.set_num_threads(4)
torch.manual_seed(0)
src, out = sys.argv[1], sys.argv[2]
CAT = sys.argv[3] if len(sys.argv) > 3 else "experiments/interp/mistakes_n9_puzzles.csv"
NDEV, NTEST, NCAUSAL = 1500, 1000, 400
log = lambda *a: print(*a, flush=True)
hk = Hooked(src)
L, D = hk.L, hk.D

lines = {r["PuzzleId"]: r["Moves"].split() for r in csv.DictReader(open("data/puzzles.csv"))}
cat = list(csv.DictReader(open(CAT)))
items = []
for r in cat:
    mv = lines[r["puzzle_id"]]
    if r["first_move_ok"] != "1" or len(mv) < 4:
        continue
    bd = chess.Board(r["fen"])
    b, c, e, flip = encode_fen(bd.fen())
    sq = lambda u: (uci_to_idx(u, flip) // 64, uci_to_idx(u, flip) % 64)
    (f1, t1), (f2, t2), (f3, t3) = sq(mv[1]), sq(mv[2]), sq(mv[3])
    items.append({"id": r["puzzle_id"], "split": r["split"], "fen": bd.fen(), "board": b.astype(np.int64), "aux": (c, e), "flip": flip,
                  "M1": uci_to_idx(mv[1], flip), "M1 to": t1, "M1 from": f1, "M2 from": f2, "M2 to": t2, "M3 from": f3, "M3 to": t3})
dev = [x for x in items if x["split"] == "dev"][:NDEV]
test = [x for x in items if x["split"] == "test"][:NTEST]
log(f"{len(items)} puzzles with >= 3 solution moves solved at move 1; dev {len(dev)}, test {len(test)}")

TARGETS = {
    "M1 to (the move being chosen)": ("M1 to", lambda x: True),
    "M2 from (reply's piece)": ("M2 from", lambda x: True),
    "M2 to (reply's square)": ("M2 to", lambda x: True),
    "M2 to, not a recapture on M1's square": ("M2 to", lambda x: x["M2 to"] != x["M1 to"]),
    "M3 to (our follow-up square)": ("M3 to", lambda x: True),
    "M3 to, a new square (not M1/M2 from/to)": ("M3 to", lambda x: x["M3 to"] not in (x["M1 from"], x["M1 to"], x["M2 from"], x["M2 to"])),
}


def tensors(group):
    b = torch.tensor(np.stack([x["board"] for x in group]))
    a = torch.tensor(np.array([x["aux"] for x in group], dtype=np.int64))
    return b, a


def residuals(model_hk, group):
    R = None
    with torch.no_grad():
        for i in range(0, len(group), 100):
            b, a = tensors(group[i:i + 100])
            o = model_hk.run(b, a, keep=("resid",))
            xs = [o.resid["emb"]] + [o.resid[(li, "post")] for li in range(model_hk.L)]
            R = [[x] for x in xs] if R is None else [r + [x] for r, x in zip(R, xs)]
    return [torch.cat(r) for r in R]


def board_features(group):
    b, _ = tensors(group)
    rel = relations(b).float()  # (N, R, 64, 64)
    f = torch.cat([F.one_hot(b, 13).float(), rel.sum(3).transpose(1, 2), rel.sum(2).transpose(1, 2)], -1)  # (N, 64, 13+20)
    return f


def train_probe(Xtr, ytr, Xte, yte, steps=400, bias_only=False):
    mu, sd = Xtr.reshape(-1, Xtr.shape[-1]).mean(0), Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    w = torch.zeros(Xtr.shape[-1], requires_grad=True)
    bsq = torch.zeros(64, requires_grad=True)
    opt = torch.optim.Adam([w, bsq], lr=0.02)
    for _ in range(steps):
        s = bsq[None].expand(len(Xtr), -1) + (0 if bias_only else Xtr @ w)
        loss = F.cross_entropy(s, ytr) + 1e-3 * (w ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        s = bsq[None].expand(len(Xte), -1) + (0 if bias_only else Xte @ w)
        top3 = s.topk(3, -1).indices
        return float((s.argmax(1) == yte).float().mean()), float((top3 == yte[:, None]).any(1).float().mean())


def probe_suite(Rd, Rt, tag):
    outp = {}
    for tname, (key, cond) in TARGETS.items():
        di = [k for k, x in enumerate(dev) if cond(x)]
        ti = [k for k, x in enumerate(test) if cond(x)]
        ytr = torch.tensor([dev[k][key] for k in di])
        yte = torch.tensor([test[k][key] for k in ti])
        accs = [train_probe(R[di].float(), ytr, Rt_[ti].float(), yte) for R, Rt_ in zip(Rd, Rt)]
        outp[tname] = {"n_train": len(di), "n_test": len(ti), "top1 by stage (emb, L1..)": [a[0] for a in accs], "top3 by stage": [a[1] for a in accs]}
        log(tag, tname, " ".join(f"{a[0]:.2f}" for a in accs))
    return outp


res = {"model": src, "puzzles": {"eligible": len(items), "dev": len(dev), "test": len(test)}}
# baselines that do not need the network
Fd, Ft = board_features(dev), board_features(test)
base = {}
for tname, (key, cond) in TARGETS.items():
    di = [k for k, x in enumerate(dev) if cond(x)]
    ti = [k for k, x in enumerate(test) if cond(x)]
    ytr = torch.tensor([dev[k][key] for k in di])
    yte = torch.tensor([test[k][key] for k in ti])
    base[tname] = {"square prior only": train_probe(Fd[di], ytr, Ft[ti], yte, bias_only=True)[0],
                   "board features (piece + told-relation counts)": train_probe(Fd[di], ytr, Ft[ti], yte)[0]}
res["baselines (top-1)"] = base
log("baselines", base)

Rd, Rt = residuals(hk, dev), residuals(hk, test)
res["probes"] = probe_suite(Rd, Rt, "trained")
del Rd

# random-initialised network
rnd = Hooked.__new__(Hooked)
torch.manual_seed(123)
cfg = hk.cfg
rnd.m = Pawn(Config(**{k: getattr(cfg, k) for k in cfg.__dataclass_fields__})).eval()
for p_ in rnd.m.parameters():
    p_.requires_grad_(False)
rnd.cfg, rnd.L, rnd.H, rnd.D, rnd.HD, rnd.name = cfg, hk.L, hk.H, hk.D, hk.HD, "random init"
rnd.geom = (rnd.m.g_orth, rnd.m.g_diag, rnd.m.g_knight, rnd.m.g_king, rnd.m.g_pup, rnd.m.g_pdown, rnd.m.g_between)
Rd_r, Rt_r = residuals(rnd, dev), residuals(rnd, test)
pr = probe_suite(Rd_r, Rt_r, "random-init")
res["random-init network, best stage (top-1)"] = {k: max(v["top1 by stage (emb, L1..)"]) for k, v in pr.items()}
del Rd_r, Rt_r, rnd

# ---- causal: lookup-ablation of the residual at a square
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

ct = test[:NCAUSAL]
cb, ca = tensors(ct)
legal = [[i for i, _ in legal_moves(chess.Board(x["fen"]), x["flip"])] for x in ct]
M1 = torch.tensor([x["M1"] for x in ct])
rng = np.random.default_rng(7)


def control_square(x, target):
    avoid = {x["M1 from"], x["M1 to"], x["M2 from"], x["M2 to"], x["M3 from"], x["M3 to"]}
    same = [s for s in range(64) if s not in avoid and x["board"][s] == x["board"][target]]
    return int(rng.choice(same)) if same else None


def logp_M1(pol):
    return torch.stack([torch.log_softmax(pol[k, lg], 0)[lg.index(int(M1[k]))] for k, lg in enumerate(legal)])


with torch.no_grad():
    base_lp = logp_M1(hk.batched(cb, ca)[0])
causal = {}
for tname in ["M1 to (the move being chosen)", "M2 from (reply's piece)", "M2 to, not a recapture on M1's square", "M3 to, a new square (not M1/M2 from/to)"]:
    key, cond = TARGETS[tname]
    idx = [k for k, x in enumerate(ct) if cond(x)]
    ctrl = [control_square(ct[k], ct[k][key]) for k in idx]
    keep_ = [j for j, c in enumerate(ctrl) if c is not None]
    idx = [idx[j] for j in keep_]
    ctrl = [ctrl[j] for j in keep_]
    tsq = torch.tensor([ct[k][key] for k in idx])
    csq = torch.tensor(ctrl)
    bb, aa = cb[idx], ca[idx]
    rows_ = []
    for li in range(L):
        def make(sqs):
            def fn(x, sqs=sqs, bb=bb):
                ar = torch.arange(x.shape[0])
                x = x.clone()
                x[ar, sqs] = lookup[li][sqs, bb[ar, sqs]]
                return x
            return fn
        with torch.no_grad():
            pt_ = hk.run(bb, aa, resid_patch={(li, "post"): make(tsq)}).pol
            pc_ = hk.run(bb, aa, resid_patch={(li, "post"): make(csq)}).pol
        lp_t = torch.stack([torch.log_softmax(pt_[j, legal[k]], 0)[legal[k].index(int(M1[k]))] for j, k in enumerate(idx)])
        lp_c = torch.stack([torch.log_softmax(pc_[j, legal[k]], 0)[legal[k].index(int(M1[k]))] for j, k in enumerate(idx)])
        b0 = base_lp[idx]
        rows_.append({"after layer": li + 1, "target: mean drop in log p(M1)": float((b0 - lp_t).mean()),
                      "control: mean drop": float((b0 - lp_c).mean()),
                      "share where target drop > control drop": float(((b0 - lp_t) > (b0 - lp_c)).float().mean())})
    causal[tname] = {"n": len(idx), "rows": rows_}
    log("causal", tname, " ".join(f"{r['target: mean drop in log p(M1)']:.2f}/{r['control: mean drop']:.2f}" for r in rows_))
res["causal (lookup-ablation of the residual at the square)"] = causal
json.dump(res, open(out + ".json", "w"), indent=1)
log("wrote", out + ".json")
