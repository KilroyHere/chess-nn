"""A13 part 1: which units of the last MLP carry the penalty on sacrifices? (CPU, ~1-2 min)

    PYTHONPATH=. python tools/safety_units.py weights/n9_full_ema experiments/interp/safety_units_n9
"""
import csv, json, sys
import chess, numpy as np, torch
from pawn.board import encode_fen, uci_to_idx
from pt.engine import legal_moves
from tools.hooked import Hooked, Val, board_of, splits
from tools.sacrifice_data import is_sac, mv_of
torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 2)
src, out = sys.argv[1:3]
hk = Hooked(src); m = hk.m; L = hk.L; blk = m.blocks[L-1]; val = Val(); sp = splits(len(val)); rng = np.random.default_rng(0)
log = lambda *a: print(*a, flush=True)

def cache(b, a):
    M, Hh = [], []
    with torch.no_grad():
        for i in range(0, len(b), 100):
            o = hk.run(b[i:i+100], a[i:i+100], keep=("resid", "mlp")); M.append(o.resid[(L-1, "mid")]); Hh.append(o.mlp[L-1])
    return torch.cat(M), torch.cat(Hh)
def pol(mid, h):
    with torch.no_grad(): return torch.cat([hk.policy_from(mid[i:i+500] + blk.down(h[i:i+500])) for i in range(0, len(mid), 500)])
def ablate(h, units, mean):
    h = h.clone(); h[..., units] = mean[units]; return h

class Moves:
    """all legal moves of a set of positions, flat, with sacrifice flag and controls"""
    def __init__(s, boards, lgs, mvs):
        s.pos = torch.cat([torch.full((len(g),), k) for k, g in enumerate(lgs)]); s.idx = torch.cat(lgs); s.n = len(lgs)
        s.sac = torch.tensor([is_sac(bd, x) for bd, ms in zip(boards, mvs) for x in ms]).float()
        s.C = torch.tensor([[bd.is_capture(x), bd.gives_check(x)] + [bd.piece_type_at(x.from_square) == p for p in range(2, 7)] for bd, ms in zip(boards, mvs) for x in ms]).float()
        s.cnt = torch.bincount(s.pos, minlength=s.n).float()
    def dm(s, y):  # remove the position mean
        z = torch.zeros(s.n, *y.shape[1:]).index_add_(0, s.pos, y); return y - (z / s.cnt.view(-1, *[1]*(y.dim()-1)))[s.pos]
    def get(s, p): return p[s.pos, s.idx]
    def design(s, pre):  # sacrifice first, then log-prob without the MLP (linear spline), capture, check, piece
        lse = torch.zeros(s.n).scatter_reduce_(0, s.pos, pre, "amax", include_self=False); r = pre - lse[s.pos]
        return s.dm(torch.cat([s.sac[:, None], torch.stack([r] + [(r - k).clamp_min(0) for k in (-12, -8, -5, -2.5, -1)], 1), s.C], 1))
    def coef(s, X, y): return torch.linalg.lstsq(X.double(), s.dm(y).double().reshape(len(y), -1)).solution[0]

def val_moves(rows):
    bds = [board_of(val.boards[i], val.aux[i]) for i in rows]; lgs = [torch.tensor(val.legal(i)) for i in rows]
    return Moves(bds, lgs, [[mv_of(bd, x) for x in g.tolist()] for bd, g in zip(bds, lgs)])

D, T = sp["dev"][:1200], sp["test"][:2000]
md, hd = cache(*val.tensors(D)); mt, ht = cache(*val.tensors(T)); mean = hd.mean((0, 1)); ALL = torch.arange(len(mean))
Vd, Vt = val_moves(D), val_moves(T); log("val moves", len(Vd.idx), len(Vt.idx), "sacrifice share", float(Vt.sac.mean()))
# per-unit attribution on dev, final norm scale frozen at the real run
with torch.no_grad():
    x = md + blk.down(hd); xn = m.norm(x); sc = m.norm.weight / (x.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()
    q, k = m.pq(xn), m.pk(xn); dn = blk.down.weight  # (D, U)
    f, t, P = Vd.idx // 64, Vd.idx % 64, Vd.pos; A = torch.zeros(len(P), len(mean))
    for i in range(0, len(P), 4000):
        s_ = slice(i, i+4000); p_, f_, t_ = P[s_], f[s_], t[s_]
        A[s_] = (((k[p_, t_] @ m.pq.weight) * sc[p_, f_]) @ dn * (hd[p_, f_] - mean) + ((q[p_, f_] @ m.pk.weight) * sc[p_, t_]) @ dn * (hd[p_, t_] - mean)) * hk.cfg.policy_dim**-.5
p0d, pnd = pol(md, hd), pol(md, ablate(hd, ALL, mean)); Xd = Vd.design(Vd.get(pnd)); cu = Vd.coef(Xd, A)
order = torch.argsort(cu); full_d = float(Vd.coef(Xd, Vd.get(p0d) - Vd.get(pnd)))
res = {"model": src, "units": len(mean), "dev": {"bias, exact (logits on a sacrifice, controls held fixed)": full_d, "sum of linear unit attributions": float(cu.sum()),
       "sum of negative units": float(cu[cu < 0].sum()), "sum of positive units": float(cu[cu > 0].sum()), "top units": [[int(u), round(float(cu[u]), 3)] for u in order[:12]]}}
log(res["dev"])
# held-out: exact ablation
p0, pn = pol(mt, ht), pol(mt, ablate(ht, ALL, mean)); Xt = Vt.design(Vt.get(pn)); full = float(Vt.coef(Xt, Vt.get(p0) - Vt.get(pn)))
pos = rng.integers(0, Vt.n, (0,)); mask, tgt = val.masks(T)
def vscore(p):
    lp = torch.log_softmax(p.masked_fill(~mask, float("-inf")), -1); return {"agreement": float((lp.argmax(1) == tgt.argmax(1)).float().mean()), "ce": float(-(tgt * lp.masked_fill(~mask, 0)).sum(1).mean())}
# puzzles (test split): every sacrifice solution and 1,500 others
cat = [r for r in csv.DictReader(open("experiments/interp/mistakes_n9_puzzles.csv")) if r["split"] == "test"]
def pz(r):
    bd = chess.Board(r["fen"]); e = encode_fen(bd.fen()); lm = legal_moves(bd, e[3]); R = uci_to_idx(r["solution_first_move"], e[3]); return bd, e, lm, R, dict(lm)[R]
Z = [pz(r) for r in cat]; ps = np.array([is_sac(z[0], z[4]) for z in Z]); keep = np.r_[np.where(ps)[0], rng.permutation(np.where(~ps)[0])[:1500]]; Z = [Z[i] for i in keep]; ps = ps[keep]
mz, hz = cache(torch.tensor(np.stack([z[1][0] for z in Z]).astype(np.int64)), torch.tensor([[int(z[1][1]), int(z[1][2])] for z in Z])); Mz = Moves([z[0] for z in Z], [torch.tensor([i for i, _ in z[2]]) for z in Z], [[x for _, x in z[2]] for z in Z])
def pscore(p, beta=0.):
    ok = []; s = Mz.get(p) + beta * Mz.sac; c = [0] + torch.cumsum(Mz.cnt, 0).long().tolist()
    for i, z in enumerate(Z): ok.append(int(Mz.idx[c[i] + int(s[c[i]:c[i+1]].argmax())]) == z[3])
    ok = np.array(ok); return {"puzzles, sacrifice": float(ok[ps].mean()), "puzzles, other": float(ok[~ps].mean())}
def row(units, name):
    p = pol(mt, ablate(ht, units, mean)) if len(units) else p0
    r = {"what": name, "share of bias removed": float(Vt.coef(Xt, Vt.get(p0) - Vt.get(p))) / full, **vscore(p), **pscore(pol(mz, ablate(hz, units, mean)) if len(units) else pol(mz, hz))}; log({a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()}); return r
res["test"] = {"bias, exact": full, "raw mean effect on sacrifices / others": [float(Vt.dm(Vt.get(p0) - Vt.get(pn))[Vt.sac == s].mean()) for s in (1, 0)], "n puzzles": [int(ps.sum()), int((~ps).sum())], "val moves": len(Vt.idx), "sacrifice share": float(Vt.sac.mean())}
log(res["test"]); size = torch.argsort(-A.abs().mean(0)); rows = [row([], "intact"), row(ALL, "whole last MLP")]
for n in (1, 2, 4, 8, 16, 32, 64): rows.append(row(order[:n], f"top {n} by bias"))
for n in (8, 32): rows.append(row(size[:n], f"top {n} by overall size"))
for s in range(3): rows.append(row(torch.tensor(rng.permutation(len(mean))[:32]), f"32 random ({s})"))
res["ablations"] = rows
# calibration of the penalty: best constant on sacrifices for Stockfish's targets
tp = Vd.get(val.masks(D)[1]); b_ = torch.zeros(1, requires_grad=True); opt = torch.optim.LBFGS([b_], max_iter=50); l0 = Vd.get(p0d)
def nll(V, l, tp):
    mx = torch.zeros(V.n).scatter_reduce_(0, V.pos, l.detach(), "amax", include_self=False)[V.pos]; e = torch.exp(l - mx); return -(tp * (l - mx - torch.log(torch.zeros(V.n).index_add_(0, V.pos, e))[V.pos])).sum() / V.n
def cl(): opt.zero_grad(); z = nll(Vd, l0 + b_ * Vd.sac, tp); z.backward(); return z
opt.step(cl); beta = float(b_); tt = Vt.get(tgt); g = lambda b: float(nll(Vt, Vt.get(p0) + b * Vt.sac, tt))
res["calibration"] = {"best constant on sacrifices (dev)": beta, "test ce before": g(0.), "test ce after": g(beta), "test ce at +1 / -1": [g(1.), g(-1.)], "puzzles at best constant": pscore(pol(mz, hz), beta), "puzzles at +1": pscore(pol(mz, hz), 1.)}
log(res["calibration"]); json.dump(res, open(out + ".json", "w"), indent=1)
