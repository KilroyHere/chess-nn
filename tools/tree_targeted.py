"""Targeted edits: flip a tree's root condition by removing one piece, against a same-side control removal. Exploratory part of experiments/trees/DESIGN.md

    PYTHONPATH=. python tools/tree_targeted.py DATA.npz CENSUS.json OUT.json
"""
import json, sys
import numpy as np, torch
import tools.tree_features as T
from tools.hooked import Hooked, board_of
from tools.tree_feats import N_PIECE_FACTS, square_facts

torch.set_num_threads(4)
T.load(sys.argv[1]); C = json.load(open(sys.argv[2])); D, names = T.G["D"], T.G["names"]; F = [r["feature"] for r in C["features"] if r.get("tree 8", {}).get("R2", 0) >= .5]; F += [f for f in T.U.values() if f not in F]
B, A, X = D["test_b"], D["test_a"], T.G["X_test"].reshape(len(D["test_b"]), 64, -1); rng = np.random.default_rng(3); jobs, info = [], {}
for f in F:
    y = T.act("dev", f); ix, w = T.sample(y, np.random.default_rng(f)); t = T.cart(8).fit(T.G["X_dev"][ix], y[ix], w); j, c = int(t.tree_.feature[0]), float(t.tree_.threshold[0]); hi = t.tree_.value[t.tree_.children_right[0]].item() > t.tree_.value[t.tree_.children_left[0]].item()
    info[f] = {"root": f"{names[j]} {'>' if hi else '<='} {c:.1f}", "piece fact": j < N_PIECE_FACTS}
    if j < N_PIECE_FACTS: continue
    yt = T.act("test", f).reshape(-1, 64); on = yt > 0; ok = (yt >= np.quantile(yt[on], .75)) & ((X[..., j] > c) == hi); cand = rng.permutation(np.argwhere(ok)); n = 0
    seen = set()
    for r, s in cand[:200]:
        if n >= 40: break
        if r in seen: continue
        P = [p for p in np.flatnonzero((B[r] > 0) & (B[r] != 6) & (B[r] != 12)) if p != s]; E = np.repeat(B[r][None], len(P), 0); E[np.arange(len(P)), P] = 0; a = np.repeat(A[r][None], len(P), 0); a[:, 1] = 0
        for bit, q in ((1, 7), (2, 0), (4, 63), (8, 56)): a[[p == q for p in P], 0] &= ~bit
        v = square_facts(E, a)[0][:, s, j]; flip = (v > c) != hi; fl, no = [i for i in rng.permutation(len(P)) if flip[i]], [i for i in rng.permutation(len(P)) if not flip[i]]
        legal = lambda i: board_of(E[i], a[i]).is_valid(); fl = next((i for i in fl if legal(i)), None)
        if fl is None: continue
        same = [i for i in no if (B[r][P[i]] < 7) == (B[r][P[fl]] < 7)]; ct = next((i for i in same if legal(i)), None)
        if ct is None: continue
        seen.add(r); n += 1; jobs.append((f, r, s, yt[r, s], E[fl], a[fl], E[ct], a[ct]))
    info[f]["boards"] = n
print(len(F), "features,", len(jobs), "boards", flush=True)
hk = Hooked("weights/n9_full_ema"); Z = torch.load("experiments/interp/sae/L8.pt", weights_only=False); W, be, bd, mu, sd = (Z[k].float() for k in ("enc_w", "enc_b", "b_dec", "mu", "sd"))
class Stop(Exception): pass
def code(b, a, f, s):
    out = []
    for i in range(0, len(b), 200):
        box = {}
        def g(x): box["x"] = x; raise Stop
        try:
            with torch.no_grad(): hk.run(torch.tensor(b[i:i+200]), torch.tensor(a[i:i+200]), resid_patch={(7, "post"): g})
        except Stop: pass
        x = box["x"][torch.arange(len(box["x"])), torch.tensor(s[i:i+200])]; z = torch.relu(((x - mu) / sd - bd) @ W.T + be); v, k = z.topk(32, -1); out.append(torch.zeros_like(z).scatter_(-1, k, v)[torch.arange(len(x)), torch.tensor(f[i:i+200])].detach().numpy())
    return np.concatenate(out)
f, r, s, y0 = (np.array([q[k] for q in jobs]) for k in range(4)); st = lambda k: np.stack([q[k] for q in jobs]); fl, ct = code(st(4), st(5), f, s), code(st(6), st(7), f, s); base = code(B[r], A[r], f, s); assert np.abs(base - y0).max() < 1e-2
for g in F:
    k = f == g
    if k.sum() >= 10: info[g] |= {"left after the flip": round(float(fl[k].sum() / y0[k].sum()), 3), "left after the control": round(float(ct[k].sum() / y0[k].sum()), 3)}
k = [v for v in info.values() if "left after the flip" in v]; d = np.array([v["left after the control"] - v["left after the flip"] for v in k])
res = {"features": {int(a): b for a, b in info.items()}, "summary": {"features tested": len(k), "root is a piece fact": sum(v["piece fact"] for v in info.values()), "too few boards": len(F) - len(k) - sum(v["piece fact"] for v in info.values()), "median left after flip / control": [float(np.median([v[q] for v in k])) for q in ("left after the flip", "left after the control")], "share using the concept (>= 50 points)": float((d >= .5).mean()), "median difference": float(np.median(d))}}
json.dump(res, open(sys.argv[3], "w"), indent=1); print(json.dumps(res["summary"], indent=0)); [print(u, info[x]) for u, x in T.U.items()]
