"""A14: does the judgement of a move follow the opponent's reply? (CPU, ~1 min)

    PYTHONPATH=. python tools/reply_test.py weights/n9_full_ema experiments/interp/reply_test_n9 [threads]
"""
import json, sys
import chess, numpy as np, torch
from pawn.board import encode_fen
from tools.hooked import Hooked, Val, splits
torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 4)
src, out = sys.argv[1:3]; hk = Hooked(src); L = hk.L; rng = np.random.default_rng(0)
D = [json.loads(x) for x in open("experiments/interp/reply_edits.jsonl")]; N = len(D); cls = np.array([d["class"] for d in D])
def enc(k):
    e = [encode_fen(d[k]) for d in D]; assert not any(x[3] for x in e)
    return torch.tensor(np.stack([x[0] for x in e]).astype(np.int64)), torch.tensor([[int(x[1]), int(x[2])] for x in e])
M, B, R = (torch.tensor([d[k] for d in D]) for k in "MBR"); X0, Xr, Xc = (torch.tensor([d[k] for d in D]) for k in ("x", "xr", "xc")); ar = torch.arange(N)
val = Val(); dv = splits(len(val))["dev"][:500]
with torch.no_grad(): mm = torch.cat([hk.run(*val.tensors(dv[i:i+100]), keep=("mlp_out",)).mlp_out[L-1] for i in range(0, 500, 100)]).mean((0, 1))
def margin(p): return (p[ar, M] - p[ar, B]).numpy()
def go(k, keep=False):
    b, a = enc(k); P, Q, V, H = [], [], [], []
    with torch.no_grad():
        for i in range(0, N, 100):
            o = hk.run(b[i:i+100], a[i:i+100], keep=("resid",)); P.append(o.pol); Q.append(hk.policy_from(o.resid[(L-1, "mid")] + mm)); H.append([o.resid[(l, "post")] for l in range(L)] if keep else 0)
    return margin(torch.cat(P)), margin(torch.cat(Q)), [torch.cat([h[l] for h in H]) for l in range(L)] if keep else None
O, Rs, C = go("fen", True), go("rescue"), go("control")
def ci(v, f=np.mean, n=2000):
    v = np.asarray(v, float); b = [f(v[rng.integers(0, len(v), len(v))]) for _ in range(n)]; return [round(float(f(v)), 3), *np.percentile(b, [2.5, 97.5]).round(3).tolist()]
dw = np.array([[d["d_rescue"], d["d_control"]] for d in D]); E = np.stack([Rs[0] - O[0], C[0] - O[0], Rs[1] - O[1], C[1] - O[1]], 1); eff, pre = E[:, 0] - E[:, 1], E[:, 2] - E[:, 3]; gain = dw[:, 0] - dw[:, 1]
res = {"model": src, "n": {c: int((cls == c).sum()) for c in ("reply", "static")}, "by class": {}}
ratio = lambda v: v[:, 0].sum() / v[:, 1].sum()
def summ(m):
    return {"n": int(m.sum()), "margin on the original board": ci(O[0][m]), "rescue - original": ci(E[m, 0]), "control - original": ci(E[m, 1]), "rescue - control (logits)": ci(eff[m]), "share of pairs with rescue > control": ci(eff[m] > 0),
            "true gain (win prob)": round(float(gain[m].mean()), 3), "logits per point of win prob": ci(np.c_[eff[m], gain[m] * 100], ratio), "same without the last MLP": ci(pre[m]), "added by the last MLP": ci(eff[m] - pre[m]),
            "M preferred to B: original / rescue / control": [round(float((x[0][m] > 0).mean()), 3) for x in (O, Rs, C)], "should be preferred after rescue": round(float(np.mean([d["d_rescue"] > d["loss"] for d, k in zip(D, m) if k])), 3)}
for c in ("reply", "static"): res["by class"][c] = summ(cls == c)
r_, s_ = np.where(cls == "reply")[0], np.where(cls == "static")[0]; per = lambda i: eff[i].sum() / (100 * gain[i].sum())
bs = [per(rng.choice(r_, len(r_))) / per(rng.choice(s_, len(s_))) for _ in range(2000)]; res["reply / static sensitivity"] = [round(float(per(r_) / per(s_)), 3), *np.percentile(bs, [2.5, 97.5]).round(3).tolist()]
how = np.array([d["how"] for d in D]); thr = np.array([d["reply_is_standing_threat"] is True for d in D]); cap = np.array([chess.Board(d["fen"]).piece_at(d["R"] % 64) is not None for d in D]); rep = cls == "reply"
Rchk = []
for d in D:
    x = chess.Board(d["fen"]); m = chess.Move(d["M"] // 64, d["M"] % 64)
    if x.piece_type_at(m.from_square) == 1 and m.to_square >= 56: m.promotion = 5
    x.push(m); q = chess.Move(d["R"] // 64, d["R"] % 64)
    if x.piece_type_at(q.from_square) == 1 and q.to_square < 8: q.promotion = 5
    Rchk.append(x.gives_check(q))
Rchk = np.array(Rchk)
res["reply class, subgroups"] = {k: {a: v for a, v in summ(rep & m).items() if a in ("n", "rescue - control (logits)", "share of pairs with rescue > control", "logits per point of win prob")} for k, m in
    {"rescue blocks R's path": how == "block", "rescue guards / hits": how == "guard", "rescue removes support": how == "support", "R was already a threat before M": thr, "R only works because of M": ~thr, "R captures": cap, "R gives check": Rchk, "R quiet": ~cap & ~Rchk, "bystander is ours": np.array([d["X"].isupper() for d in D]), "bystander is theirs": np.array([d["X"].islower() for d in D])}.items() if (rep & m).sum() >= 15}
# route: rescue run with the original board's residual copied in at some squares, after some layer
sel = np.where(rep & (E[:, 0] > 0))[0] if False else r_; g = torch.tensor(sel); br, a_ = enc("rescue"); br, a_ = br[g], a_[g]; bo = enc("fen")[0][g]; full = (Rs[0] - O[0])[sel]
F = {"R from + to": torch.stack([R // 64, R % 64], 1)[g], "M to": (M % 64)[g][:, None], "M from": (M // 64)[g][:, None], "B to": (B % 64)[g][:, None], "edited squares": torch.stack([X0, Xr], 1)[g]}
ctl = []
for j, i in enumerate(sel):  # bystanders holding the same thing as R's from- and to-squares, unchanged by the edit
    d = D[i]; used = {d["M"] // 64, d["M"] % 64, d["B"] // 64, d["B"] % 64, d["R"] // 64, d["R"] % 64, d["x"], d["xr"], d["xc"]}; pick = []
    for q in (d["R"] // 64, d["R"] % 64):
        side = lambda s: (int(bo[j, s]) > 0) + (int(bo[j, s]) > 6); c = [s for s in range(64) if s not in used and s not in pick and side(s) == side(q)]; same = [s for s in c if bo[j, s] == bo[j, q]]; pick.append(int(rng.choice(same or c or [s for s in range(64) if s not in used and s not in pick])))
    ctl.append(pick)
F["two matched bystanders"] = torch.tensor(ctl); used = torch.zeros(len(g), 64, dtype=torch.bool)
for k in ("R from + to", "M to", "M from", "B to", "edited squares"): used.scatter_(1, F[k], True)
route = {}
with torch.no_grad():
    for l in (0, 2, 4, 6, 8, 10, L - 2):
        route[l + 1] = {}
        for k, sq in list(F.items()) + [("all other squares", None)]:
            mk = ~used if sq is None else torch.zeros(len(g), 64, dtype=torch.bool).scatter_(1, sq, True); z = []
            for i in range(0, len(g), 100):
                s = slice(i, i+100); p = hk.run(br[s], a_[s], resid_patch={(l, "post"): lambda x, s=s: torch.where(mk[s][..., None], O[2][l][g[s]], x)}).pol; q = torch.arange(len(p)); z.append(p[q, M[g[s]]] - p[q, B[g[s]]])
            route[l + 1][k] = (Rs[0][sel] - torch.cat(z).numpy())  # how much of the rescue it undoes
frac = lambda v: v[:, 0].sum() / v[:, 1].sum()
res["route: share of the rescue effect undone"] = {l: {**{k: ci(np.c_[v, full], frac, 1000) for k, v in r.items()}, "R squares minus bystanders": ci(np.c_[r["R from + to"] - r["two matched bystanders"], full], frac, 1000)} for l, r in route.items()}
json.dump(res, open(out + ".json", "w"), indent=1)
for k, v in res.items():
    if isinstance(v, dict): print(k); [print("   ", a, b) if not (isinstance(b, dict) and k != "reply class, subgroups") else (print("   ", a), [print("       ", x, y) for x, y in b.items()]) for a, b in v.items()]
    else: print(k, v)
