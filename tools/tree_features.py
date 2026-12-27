"""Question A: how well do readable trees describe layer-8 sparse features? Design: experiments/trees/DESIGN.md

    PYTHONPATH=. OMP_NUM_THREADS=1 python tools/tree_features.py census  DATA.npz OUT.json [n]   400 features, 4 processes
    PYTHONPATH=. OMP_NUM_THREADS=1 python tools/tree_features.py trepan  DATA.npz OUT.json
    PYTHONPATH=. OMP_NUM_THREADS=1 python tools/tree_features.py pilot   DATA.npz OUT.json
"""
import json, sys, time
import chess, numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor, export_text
from tools.tree_feats import N_PIECE_FACTS, square_facts
from tools.trepan import Trepan

U = {x["target"]: x["feature"] for x in json.load(open("experiments/interp/pilot_features.json"))["picked"]}
G = {}  # shared with the forked workers

def load(path):
    D = np.load(path); G.update(D={k: D[k] for k in D.files})
    for t in ("dev", "dev_edit", "test", "test_edit"):
        x, G["names"] = square_facts(D[t + "_b"], D[t + "_a"]); G["X_" + t] = x.reshape(-1, x.shape[-1])
    n = len(D["test_sq"]); keep = np.ones((n, 64), bool); keep[np.arange(n), D["test_sq"]] = False; keep[D["test_sq"] < 0] = False; G["keep"] = keep.reshape(-1)

def act(tag, f):
    I, V = G["D"][tag + "_i"], G["D"][tag + "_v"]; return np.where(I == f, V, 0).sum(-1).reshape(-1).astype(np.float64)

def sample(y, rng, na=15000, ns=30000):
    on, off = np.flatnonzero(y > 0), np.flatnonzero(y == 0); a, b = rng.permutation(on)[:na], rng.permutation(off)[:ns]
    return np.r_[a, b], np.r_[np.full(len(a), len(on) / max(len(a), 1)), np.full(len(b), len(off) / len(b))]

r2 = lambda y, p: float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()) if y.var() > 0 else float("nan")
cart = lambda k: DecisionTreeRegressor(max_leaf_nodes=k, min_samples_leaf=30, random_state=0)

def scores(pred, yt, ye):
    a, k = pred(G["X_test"]), G["keep"]; d = (ye - yt)[k]; q = (pred(G["X_test_edit"]) - a)[k]
    return {"R2": r2(yt, a), "edit R2": float(1 - ((d - q) ** 2).sum() / (d ** 2).sum()) if (d ** 2).sum() > 0 else float("nan")}

def used(t): return [int(f) for f in t.tree_.feature if f >= 0]

def one(f, boosted, stab):
    rng = np.random.default_rng(f); y, yt, ye = act("dev", f), act("test", f), act("test_edit", f); X = G["X_dev"]; r = {"feature": int(f), "density": float((y > 0).mean())}
    if (y > 0).sum() < 100 or (yt > 0).sum() < 30: return r | {"skipped": "active on too few squares"}
    ix, w = sample(y, rng)
    for k in (2, 4, 8, 16, 32): t = cart(k).fit(X[ix], y[ix], w); r[f"tree {k}"] = scores(t.predict, yt, ye); r |= {"splits": used(t), "text": export_text(t, feature_names=G["names"], decimals=1)} if k == 8 else {}
    t = cart(8).fit(X[ix][:, :N_PIECE_FACTS], y[ix], w); r["tree 8, piece facts only"] = {"R2": r2(yt, t.predict(G["X_test"][:, :N_PIECE_FACTS]))}
    m, s = X[ix].mean(0), X[ix].std(0) + 1e-6; l = Ridge(1.).fit((X[ix] - m) / s, y[ix], w); r["linear"] = scores(lambda Z: l.predict((Z - m) / s), yt, ye)
    p = rng.permutation(len(y) // 64); ys = y.reshape(-1, 64)[p].reshape(-1); j, v = sample(ys, rng); r["tree 8, boards shuffled"] = {"R2": r2(yt, cart(8).fit(X[j], ys[j], v).predict(G["X_test"]))}
    if boosted: h = HistGradientBoostingRegressor(max_iter=150, learning_rate=.1, max_leaf_nodes=31, random_state=0).fit(X[ix], y[ix], w); r["boosted"] = scores(h.predict, yt, ye)
    if stab and r["tree 8"]["R2"] >= .5:
        ts, n = [], len(y) // 64
        for _ in range(10):
            bd = rng.integers(0, n, n); q = (bd[:, None] * 64 + np.arange(64)).reshape(-1); i2, w2 = sample(y[q], rng); ts.append(cart(8).fit(X[q[i2]], y[q[i2]], w2))
        root = [used(t)[0] for t in ts]; S = [set(used(t)) for t in ts]; P = np.stack([t.predict(G["X_test"]) for t in ts]); pr = [(a, b) for a in range(10) for b in range(a)]
        r["stability"] = {"same root fact": float(np.mean([x == r["splits"][0] for x in root])), "overlap of facts (Jaccard)": float(np.mean([len(S[a] & S[b]) / len(S[a] | S[b]) for a, b in pr])), "correlation of predictions": float(np.mean([np.corrcoef(P[a], P[b])[0, 1] for a, b in pr]))}
    return r

def census(n=400):
    F = list(np.random.default_rng(11).permutation(2048)[:n]); out = Parallel(4, verbose=1)(delayed(one)(int(f), i < 100, True) for i, f in enumerate(F))
    return {"features": out, "names": G["names"]}

def tre(f):
    rng = np.random.default_rng(f); y, yq, yt, ye = act("dev", f), act("dev_edit", f), act("test", f), act("test_edit", f); X, Xq = G["X_dev"], G["X_dev_edit"]; r = {"feature": int(f)}
    if (y > 0).sum() < 100 or (yt > 0).sum() < 30: return r
    ix, w = sample(y, rng); iq, wq = sample(yq, rng); nb = len(y) // 64; half = np.arange(len(y)) < len(y) // 2
    t = cart(8).fit(X[ix], y[ix], w); r["tree 8"] = scores(t.predict, yt, ye)
    ym = np.where(half, y, 0); a, b = ix[half[ix]], iq[~half[iq]]; t = cart(8).fit(np.r_[X[a], Xq[b]], np.r_[y[a], yq[b]], np.r_[w[half[ix]], wq[~half[iq]]]); r["tree 8, half the boards edited"] = scores(t.predict, yt, ye)
    for n, pool in (("TREPAN 8, no queries", None), ("TREPAN 8", (Xq[iq], yq[iq], wq))):
        t = Trepan(8).fit(X[ix], y[ix], w, pool); r[n] = scores(t.predict, yt, ye) | {"conditions": t.literals(), "text": t.text(G["names"])}
    k = r["TREPAN 8"]["conditions"] + 1; t = cart(k).fit(X[ix], y[ix], w); r["tree, equal conditions"] = scores(t.predict, yt, ye) | {"conditions": k - 1}
    return r

def enc(fen):
    b = chess.Board(fen); x = np.zeros(64, np.int64)
    for s, p in b.piece_map().items(): x[s] = p.piece_type + (0 if p.color else 6)
    c = sum(bit for bit, (col, q) in ((1, (True, 7)), (2, (True, 0)), (4, (False, 63)), (8, (False, 56))) if b.castling_rights >> q & 1); return x, np.array([c, 0 if b.ep_square is None else b.ep_square % 8 + 1])

def pilot():
    S = json.load(open("experiments/interp/pilot_cc/splits.json")); P = json.load(open("experiments/interp/pilot_cc/predictions.json")); out = {}; B = {}; rng = np.random.default_rng(5)
    def facts(items):
        x = [enc(i["fen"]) for i in items]; X, _ = square_facts(np.stack([q[0] for q in x]), np.stack([q[1] for q in x])); return X[np.arange(len(items)), [chess.parse_square(i["square"]) for i in items]], np.array([i["value"] for i in items])
    rho = lambda a, b: 0. if len(set(a)) < 2 or len(set(b)) < 2 else float(spearmanr(a, b).statistic)
    for u, f in U.items():
        Xt, yt = facts(S[u]["test"]); y = act("dev", f); X = G["X_dev"]; ix, w = sample(y, np.random.default_rng(f)); yq = act("dev_edit", f); iq, wq = sample(yq, np.random.default_rng(f)); M = {}
        for a in ("none", "real0", "real1"):
            M[a] = np.full(80, np.nan)
            for c in range(8):
                for p in ((P.get(f"si-{u}-{a}-{c}") or {}).get("json") or {}).get("predictions", []):
                    if 1 <= p["case"] <= 10: M[a][c * 10 + p["case"] - 1] = p["number"]
        t = cart(8).fit(X[ix], y[ix], w); M["tree 8"] = t.predict(Xt); T = Trepan(8).fit(X[ix], y[ix], w, (G["X_dev_edit"][iq], yq[iq], wq)); M["TREPAN 8"] = T.predict(Xt); M["one split"] = cart(2).fit(X[ix], y[ix], w).predict(Xt)
        M["boosted"] = HistGradientBoostingRegressor(max_iter=150, random_state=0).fit(X[ix], y[ix], w).predict(Xt)
        for j in (0, 1): Xs, ys = facts(S[u]["train"][j]); M[f"small{j}"] = DecisionTreeRegressor(max_leaf_nodes=8, min_samples_leaf=2, random_state=0).fit(Xs, ys).predict(Xt)
        ok = np.all([np.isfinite(v) for v in M.values()], 0); B[u] = (yt[ok], {k: v[ok] for k, v in M.items()})
        out[u] = {"feature": f, "n": int(ok.sum()), "full test": {"tree 8": r2(act("test", f), t.predict(G["X_test"])), "TREPAN 8": r2(act("test", f), T.predict(G["X_test"]))}, "tree": export_text(t, feature_names=G["names"], decimals=1), "TREPAN": T.text(G["names"])}
    def arms(u, j): y, M = B[u]; r = {a: rho(y[j], v[j]) for a, v in M.items()}; r["LLM"] = (r.pop("real0") + r.pop("real1")) / 2; r["tree 8 from the LLM's 20 cases"] = (r.pop("small0") + r.pop("small1")) / 2; return r
    for u in B: out[u]["spearman"] = {a: round(v, 3) for a, v in arms(u, np.arange(len(B[u][0]))).items()}
    boot = [{u: arms(u, rng.integers(0, len(B[u][0]), len(B[u][0]))) for u in B} for _ in range(1000)]; A = list(out["U1"]["spearman"])
    out["mean over U1-U5"] = {a: {"mean": float(np.mean([out[u]["spearman"][a] for u in B])), "minus LLM, 95%": [float(x) for x in np.quantile([np.mean([b[u][a] - b[u]["LLM"] for u in B]) for b in boot], (.025, .975))]} for a in A}; return out

if __name__ == "__main__":
    t0 = time.time(); load(sys.argv[2]); print("loaded", round(time.time() - t0), flush=True); mode = sys.argv[1]
    if mode == "census": r = census(int(sys.argv[4]) if len(sys.argv) > 4 else 400)
    elif mode == "trepan": F = list(U.values()) + [int(f) for f in np.random.default_rng(11).permutation(2048)[:100]]; r = {"features": Parallel(4, verbose=1)(delayed(tre)(f) for f in F)}
    else: r = pilot()
    json.dump(r, open(sys.argv[3], "w"), indent=1); print("done", round(time.time() - t0), flush=True)
