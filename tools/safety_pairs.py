"""A13 part 2: can the network tell sound from unsound sacrifices? (CPU, ~1 min)

    PYTHONPATH=. python tools/safety_pairs.py weights/n9_full_ema <lens cache dir or -> experiments/interp/safety_pairs_n9
"""
import json, sys, warnings
import chess, numpy as np, torch
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from tools.hooked import Hooked, Val, splits
torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 2)
src, cache, out = sys.argv[1:4]
hk = Hooked(src); L = hk.L; val = Val(); rng = np.random.default_rng(0)
P = [json.loads(x) for x in open("experiments/interp/sacrifice_pairs.jsonl")]; te = np.array([x["split"] == "test" for x in P]); N = len(P)
b, a = val.tensors([x["row"] for x in P]); S, U = (torch.tensor([x[k] for x in P]) for k in ("sound", "unsound"))
LENS = [torch.nn.Linear(hk.D, hk.D) for _ in range(L-1)] if cache != "-" else None
if LENS: [A.load_state_dict(s) for A, s in zip(LENS, torch.load(f"{cache}/tuned_lens.pt"))]
dv = splits(len(val))["dev"][:500]
with torch.no_grad():
    mm = torch.cat([hk.run(*val.tensors(dv[i:i+100]), keep=("mlp_out",)).mlp_out[L-1] for i in range(0, 500, 100)]).mean((0, 1))
lg = [torch.tensor(val.legal(x["row"])) for x in P]; F, G, lens, d0 = [[] for _ in range(L+1)], [[] for _ in range(L+1)], [], []
with torch.no_grad():
    for i in range(0, N, 100):
        s, u, bb, aa = S[i:i+100], U[i:i+100], b[i:i+100], a[i:i+100]; ar = torch.arange(len(s))
        o = hk.run(bb, aa, keep=("resid",)); p1 = hk.run(bb, aa, mlp_patch={L-1: mm}).pol; c = lambda p: torch.stack([p[k] - p[k, lg[i+k]].mean() for k in range(len(p))]); q0, q1 = c(o.pol), c(p1)
        d0.append(torch.stack([q0[ar, s], q0[ar, u], q1[ar, s], q1[ar, u]], 1))
        for l in range(L+1):
            x = hk.m.norm(o.resid["emb"] if l == 0 else o.resid[(l-1, "post")])
            F[l].append(torch.cat([x[ar, s % 64], x[ar, s // 64]], 1)); G[l].append(torch.cat([x[ar, u % 64], x[ar, u // 64]], 1))
        if LENS: lens.append(torch.stack([(lambda p: p[ar, s] - p[ar, u])(hk.policy_from(LENS[l](o.resid[(l, "post")])) if l < L-1 else o.pol) for l in range(L)], 1))
F, G = ([torch.cat(x).numpy().astype(float) for x in y] for y in (F, G)); d0 = torch.cat(d0).numpy()
def ci(v, n=2000): v = np.asarray(v, float); m = v[rng.integers(0, len(v), (n, len(v)))].mean(1); return [round(float(v.mean()), 3), *np.percentile(m, [2.5, 97.5]).round(3).tolist()]
eff_s, eff_u = d0[:, 0] - d0[:, 2], d0[:, 1] - d0[:, 3]; pre = d0[:, 2] - d0[:, 3]; dif = eff_s - eff_u
X = np.c_[np.ones(N), pre]; w = np.linalg.lstsq(X[te], dif[te], rcond=None)[0]; near = te & (np.abs(pre) < 2)
res = {"model": src, "pairs dev/test": [int((~te).sum()), int(te.sum())], "last MLP effect, test [mean, ci]": {"sound": ci(eff_s[te]), "unsound": ci(eff_u[te]), "sound minus unsound": ci(dif[te]), "same, pairs within 2 logits before it": ci(dif[near]) + [int(near.sum())], "regression: at equal prior / per logit of prior gap": w.round(3).tolist()},
       "sound ranked above unsound, test": {"before last MLP": ci(pre[te] > 0), "after": ci((d0[:, 0] - d0[:, 1])[te] > 0)}}
if LENS: res["tuned lens by layer: sound above unsound, test"] = (torch.cat(lens).numpy()[te] > 0).mean(0).round(3).tolist()
# probes on pair differences; baseline = facts about the board and the two moves
def facts(x, k, fk):
    bd = chess.Board(x["fen"]); i = x[k]; f, t = i // 64, i % 64; o = x[fk]; ek, ok = bd.king(False), bd.king(True)
    r = [o["see"], o["check"], o["capture"]] + [o["piece"] == p for p in range(1, 6)] + [bd.piece_type_at(t) == p for p in range(1, 6)] + [t // 8, abs(t % 8 - 3.5), f // 8, chess.square_distance(t, ek), chess.square_distance(f, ek), chess.square_distance(t, ok)]
    r += [len(bd.attackers(c, q)) for c in (True, False) for q in (f, t)]; at0 = chess.SquareSet(bd.attacks(f)); m = chess.Move(f, t, 5 if o["piece"] == 1 and t >= 56 else None); bd.push(m)
    at = bd.attacks(t); r += [len(at), sum(1 for q in at if bd.color_at(q) is False), sum({1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}[bd.piece_type_at(q)] for q in at if bd.color_at(q) is False), len(at & chess.SquareSet(chess.BB_KING_ATTACKS[ek])), bd.legal_moves.count(), min([bd.piece_type_at(q) for q in bd.attackers(False, t)], default=0), bd.is_pinned(True, t), len(at0)]
    return np.array(r, float)
FS, FU = np.stack([facts(x, "sound", "fs") for x in P]), np.stack([facts(x, "unsound", "fu") for x in P])
def prep(A, B, tr): z = np.r_[A[tr], B[tr]]; return (A - B) / (z.std(0) + 1e-6)
def fit(D, C, tr): return LogisticRegression(C=C, fit_intercept=False, max_iter=500).fit(np.r_[D[tr], -D[tr]], np.r_[np.ones(len(tr)), np.zeros(len(tr))]).coef_[0]
def score(parts, tr, ev):  # C chosen by 4-fold CV inside tr
    D = np.hstack([prep(A, B, tr) * s for A, B, s in parts]); gk = list(GroupKFold(4).split(tr, groups=[P[i]["row"] for i in tr]))
    best = max((3e-4, 1e-3, 3e-3, 1e-2, 3e-2), key=lambda C: np.mean([((D[tr[v]] @ fit(D, C, tr[u])) > 0).mean() for u, v in gk])); return (D[ev] @ fit(D, best, tr)) > 0
dev, tst = np.where(~te)[0], np.where(te)[0]; fold = rng.integers(0, 5, N)
def both(parts):
    h = np.zeros(N, bool)
    for f in range(5): h[fold == f] = score(parts, np.where(fold != f)[0], np.where(fold == f)[0])
    return score(parts, dev, tst), h
base = both([(FS, FU, 3.)]); res["probe: sound above unsound"] = {"board facts": {"test": ci(base[0]), "5-fold, all pairs": ci(base[1])}}
for l in (0, 1, L//2 - 3, L//2, L//2 + 2, L - 3, L - 2, L - 1, L):
    r = both([(FS, FU, 3.), (F[l], G[l], 1.)]); res["probe: sound above unsound"][f"board facts + layer {l}"] = {"test": ci(r[0]), "minus facts, test": ci(r[0].astype(float) - base[0]), "5-fold, all pairs": ci(r[1]), "minus facts, 5-fold": ci(r[1].astype(float) - base[1])}
print(json.dumps(res, indent=1)); json.dump(res, open(out + ".json", "w"), indent=1)
