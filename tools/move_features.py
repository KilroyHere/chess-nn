"""Check of the pilot LLM's claims about layer-8 features U1-U5: each marks squares one kind of piece can move to. Fresh test boards. CPU, ~1 min.

    PYTHONPATH=. python tools/move_features.py experiments/interp/move_features.json

Claims, written down from the explanations before this ran: U1 our bishop, U2 our knight, U3 their knight, U4 our pawn push, U5 any strong move of theirs (tested as: any piece of theirs can move there).
"""
import json, sys
import chess, numpy as np, torch
from tools.hooked import Hooked, Val, board_of, splits
torch.set_num_threads(2); torch.set_grad_enabled(False); hk = Hooked("weights/n9_full_ema"); val = Val(); S = splits(len(val)); rows = np.random.default_rng(22).permutation(S["test"])[1700:2700]
PK = json.load(open("experiments/interp/pilot_features.json"))["picked"]; F = [x["feature"] for x in PK]; b, a = val.tensors(rows); bds = [board_of(val.boards[i], val.aux[i]) for i in rows]; N = len(rows)
names = [f"{w} {p}" for w in ("our", "their") for p in ("pawn push", "pawn capture", "knight", "bishop", "rook", "queen", "king")] + ["any of ours", "any of theirs"]; T = np.zeros((N, 64, len(names)), bool)
for r, bd in enumerate(bds):
    for c in (True, False):
        o = 0 if c else 7; x = bd.copy(stack=False); x.turn = c; x.ep_square = None
        for m in x.pseudo_legal_moves:
            p = x.piece_type_at(m.from_square); j = o + (int(x.is_capture(m)) if p == 1 else p); T[r, m.to_square, j] = T[r, m.to_square, 14 + (not c)] = True
Tf = torch.tensor(T.reshape(-1, len(names)))
def auc(v, y):
    r = torch.argsort(torch.argsort(v)).double(); z = v == 0; r[z] = r[z].mean() if z.any() else 0; k = y.sum().item(); return float((r[y].sum() - k * (k - 1) / 2) / (k * (len(y) - k))) if 0 < k < len(y) else float("nan")
def codes(l):
    Z = torch.load(f"experiments/interp/sae/L{l}.pt", weights_only=False); W, be, dec, bd_, mu, sd = (Z[k].float() for k in ("enc_w", "enc_b", "dec", "b_dec", "mu", "sd")); out = []
    for i in range(0, N, 250):
        x = hk.run(b[i:i+250], a[i:i+250], keep=("resid",)).resid[(l - 1, "post")]; z = torch.relu(((x - mu) / sd - bd_) @ W.T + be); v, q = z.topk(Z["k"], -1); out.append(torch.zeros_like(z).scatter_(-1, q, v))
    return torch.cat(out), dec * sd
C, dirs = codes(8); claim = dict(zip(("U1", "U2", "U3", "U4", "U5"), ("our bishop", "our knight", "their knight", "our pawn push", "any of theirs"))); res = {"positions": N, "features": {}}
lg = torch.zeros(N, 4096, dtype=torch.bool); piece = torch.zeros(N, 4096, dtype=torch.long)
for r, bd in enumerate(bds):
    for m in bd.legal_moves: q = m.from_square * 64 + m.to_square; lg[r, q] = True; piece[r, q] = bd.piece_type_at(m.from_square)
def run(fn=None): return torch.cat([hk.run(b[i:i+250], a[i:i+250], resid_patch={(7, "post"): (lambda x, i=i: fn(x, i))} if fn else None).pol for i in range(0, N, 250)])
base = run(); PT = {"our bishop": 3, "our knight": 2, "our pawn push": 1}
for u, f in zip(claim, F):
    v = C[..., f].reshape(-1); A = {n: auc(v, Tf[:, j]) for j, n in enumerate(names)}; y = Tf[:, names.index(claim[u])]; on = v > 0; top = v >= v[on].quantile(.75); best = max(A, key=A.get)
    r = {"claim": claim[u], "AUC of the claim": round(A[claim[u]], 3), "best label": [best, round(A[best], 3)], "next best": sorted([(round(x, 3), n) for n, x in A.items() if n != claim[u]], reverse=True)[:2], "claim true when active / strongly active / anywhere": [round(float(q.float().mean()), 3) for q in (y[on], y[top], y)], "active when the claim is true": round(float(on[y].float().mean()), 3)}
    p = run(lambda x, i: x - C[i:i+250, :, f:f+1] * dirs[f]); d = p - base; d = d - (d * lg).sum(1, keepdim=True) / lg.sum(1, keepdim=True); act = (C[..., f] > 0)[:, None, :].expand(N, 64, 64).reshape(N, 4096)
    grp = {"claimed piece's moves to squares where it is active": lambda pt: lg & act & (piece == pt), "other pieces' moves to the same squares": lambda pt: lg & act & (piece != pt), "claimed piece's moves elsewhere": lambda pt: lg & ~act & (piece == pt)}
    pt = PT.get(claim[u]); r["logit change when removed"] = {k: [round(float(d[g(pt)].mean()), 3), int(g(pt).sum())] for k, g in grp.items()} if pt else {"our moves to squares where it is active": [round(float(d[lg & act].mean()), 3), int((lg & act).sum())], "our moves from squares where it is active": [round(float(d[lg & (C[..., f] > 0)[:, :, None].expand(N, 64, 64).reshape(N, 4096)].mean()), 3), int((lg & (C[..., f] > 0)[:, :, None].expand(N, 64, 64).reshape(N, 4096)).sum())], "all other moves": [round(float(d[lg & ~act].mean()), 3), int((lg & ~act).sum())]}
    res["features"][u] = r; print(u, f, json.dumps(r), flush=True)
# how common are move-map features? every label against every feature, three layers
import scipy.stats as st
old = json.load(open("experiments/interp/sae/L8_top.json"))
for l in (4, 8, 12):
    c = C if l == 8 else codes(l)[0]; X = c.reshape(-1, 2048); sub = torch.tensor(np.random.default_rng(0).permutation(len(X))[:24000]); X, Y = X[sub].numpy(), Tf[sub].double().numpy(); best = np.zeros(2048); al = (X > 0).sum(0) >= 20
    R = np.apply_along_axis(st.rankdata, 0, X); k = Y.sum(0); U = (R.T @ Y - k * (k + 1) / 2) / (k * (len(X) - k)); best = U.max(1); lab = {int(q): v[1] for q, v in json.load(open(f"experiments/interp/sae/L{l}_top.json"))["best_label"].items()}; o = np.array([lab.get(i, 0) for i in range(2048)])
    prec = np.array([[Y[X[:, i] > 0, j].mean() for j in range(14)] if al[i] else [0] * 14 for i in range(2048)]); pb = prec.max(1); lift = (prec / np.maximum(Y[:, :14].mean(0), 1e-9)).max(1)
    res[f"layer {l}"] = {"features active on 20+ of 24,000 squares": int(al.sum()), "best move label AUC >= 0.9": round(float((best[al] >= .9).mean()), 3), "best old label AUC >= 0.9 (A8)": round(float((o[al] >= .9).mean()), 3), "one piece kind can move there in >= 80% of active squares": round(float((pb[al] >= .8).mean()), 3), "in >= 90%": round(float((pb[al] >= .9).mean()), 3)}; print(l, res[f"layer {l}"], flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
