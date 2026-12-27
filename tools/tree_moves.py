"""Question B: do readable trees of the network's move preferences say anything about this network? Design: experiments/trees/DESIGN.md

    PYTHONPATH=. python tools/tree_moves.py data DATA.npz        9M, 1M and Stockfish 16 (depth 8) on every legal move
    PYTHONPATH=. python tools/tree_moves.py fit  DATA.npz OUT.json [centred]
"""
import json, sys, time
import numpy as np
from joblib import Parallel, delayed

CENTRE = "centred" in sys.argv  # exploratory: subtract each position's mean from the target, so that no split is spent on how many moves there are

def feats(b, a):
    from tools.hooked import board_of
    from tools.tree_feats import move_facts
    return [move_facts(board_of(x, y)) for x, y in zip(b, a)]

def engine(b, a, depth=8):
    import chess, chess.engine
    from pawn.board import cp_to_wp
    from tools.hooked import board_of
    e = chess.engine.SimpleEngine.popen_uci("/usr/games/stockfish"); e.configure({"Threads": 1, "Hash": 64}); out = []
    for x, y in zip(b, a):
        bd, d = board_of(x, y), {}
        if not bd.status() & chess.STATUS_TOO_MUCH_MATERIAL:  # one validation board has 48 pawns and crashes Stockfish 16; fit() leaves it out
            for l in e.analyse(bd, chess.engine.Limit(depth=depth), multipv=bd.legal_moves.count()):
                m = l["pv"][0]
                if m.promotion in (None, 5): c = l["score"].white().score(mate_score=10000); d[m.from_square * 64 + m.to_square] = (float(cp_to_wp(c)), c)
        out.append(d)
    e.quit(); return out

def data(path):
    import torch
    from tools.hooked import Hooked, Val, splits
    from tools.tree_feats import remove_piece
    val = Val(); S = splits(len(val)); rng = np.random.default_rng(8); dv, te = rng.permutation(S["dev"])[:6000], rng.permutation(S["test"])[:2500]; D = {}; sets = {"dev": (val.boards[dv], val.aux[dv]), "test": (val.boards[te], val.aux[te])}
    for n, k in (("dev", 3000), ("test", 1500)): b, a, sq = remove_piece(sets[n][0][:k], sets[n][1][:k], rng); sets[n + "_edit"] = (b, a); D[n + "_edit_sq"] = sq
    t = time.time(); C = lambda x: np.array_split(x, 16)
    with Parallel(4) as par:
        for n, (b, a) in sets.items():
            F = sum(par(delayed(feats)(x, y) for x, y in zip(C(b), C(a))), []); D[n + "_m"] = np.concatenate([m for m, _ in F]); D[n + "_X"] = np.concatenate([x for _, x in F]); D[n + "_p"] = np.repeat(np.arange(len(F)), [len(m) for m, _ in F]); print(n, len(D[n + "_m"]), "moves", round(time.time() - t), "s", flush=True)
        for n in ("dev", "test"):
            b, a = sets[n]; E = sum(par(delayed(engine)(x, y) for x, y in zip(C(b), C(a))), []); q = [E[p].get(int(m), (np.nan, np.nan)) for p, m in zip(D[n + "_p"], D[n + "_m"])]; D[n + "_sf"], D[n + "_cp"] = np.array(q).T; print(n, "engine; missing", int(np.isnan(D[n + "_sf"]).sum()), round(time.time() - t), "s", flush=True)
    torch.set_num_threads(4)
    for w, path_ in (("9M", "weights/n9_full_ema"), ("1M", "weights/l1long_d14_ema")):
        hk = Hooked(path_)
        for n, (b, a) in sets.items():
            pol = hk.batched(torch.tensor(b), torch.tensor(a), bs=200)[0].numpy(); p, m = D[n + "_p"], D[n + "_m"]; z = pol[p, m].astype(np.float64); s = np.flatnonzero(np.r_[True, p[1:] != p[:-1]]); mx = np.maximum.reduceat(z, s)[p]; D[f"{n}_{w}"] = z - mx - np.log(np.add.reduceat(np.exp(z - mx), s))[p]
        print(w, round(time.time() - t), "s", flush=True)
    np.savez(path, **D); print("wrote", flush=True)

def target(v, p):
    """1/log2(1 + rank) of each move within its position (ties share the average rank)."""
    from scipy.stats import rankdata
    s = np.flatnonzero(np.r_[True, p[1:] != p[:-1]]); return np.concatenate([1 / np.log2(1 + rankdata(-x)) for x in np.split(v, s[1:])])

def fit(path):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.tree import DecisionTreeRegressor, export_text
    from tools.tree_feats import MOVE_NAMES
    from tools.trepan import Trepan
    D = dict(np.load(path)); nan = {n: np.unique(D[n + "_p"][np.isnan(D[n + "_cp"])]) for n in ("dev", "test")}
    for n, bad in nan.items():
        ok = ~np.isin(D[n + "_p"], bad)
        for k in [k for k in D if k.startswith(n + "_") and "edit" not in k]: D[k] = D[k][ok]
    print("positions left out (no engine score):", {n: len(b) for n, b in nan.items()}, flush=True); rng = np.random.default_rng(0); W = ("9M", "1M", "SF"); L = {n: {"9M": D[n + "_9M"], "1M": D[n + "_1M"], "SF": D.get(n + "_cp")} for n in ("dev", "test", "dev_edit", "test_edit")}
    X, Xt, p, pt = D["dev_X"], D["test_X"], D["dev_p"], D["test_p"]; Y = {n: {w: target(v, D[n + "_p"]) for w, v in L[n].items() if v is not None} for n in L}; Yo = Y["test"]
    if CENTRE: Y = {n: {w: v - (np.bincount(D[n + "_p"], v) / np.maximum(np.bincount(D[n + "_p"]), 1))[D[n + "_p"]] for w, v in Y[n].items()} for n in Y}
    cart = lambda k: DecisionTreeRegressor(max_leaf_nodes=k, min_samples_leaf=50, random_state=0); r2 = lambda y, q: float(1 - ((y - q) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    st = np.flatnonzero(np.r_[True, pt[1:] != pt[:-1]]); grp = np.split(np.arange(len(pt)), st[1:]); mean_ci = lambda v, n=1000: [float(v.mean())] + [float(x) for x in np.quantile(np.random.default_rng(1).choice(v, (n, len(v))).mean(1), (.025, .975))]
    # pairs of moves from the same test position
    I, J = map(np.concatenate, zip(*[(g[a], g[b]) for g in grp for a, b in [np.triu_indices(len(g), 1)]]))
    def order(q, w):  # share of pairs with one of the oracle's top three that are ordered like the oracle; ties count half
        y = Yo[w]; k = (np.maximum(y[I], y[J]) >= 1 / np.log2(4) - 1e-9) & (y[I] != y[J]); d = np.sign(q[I] - q[J])[k] * np.sign(y[I] - y[J])[k]; return float(((d + 1) / 2).mean())
    def top1(q, w): y = Yo[w]; return float(np.mean([np.mean(y[g][q[g] >= q[g].max() - 1e-12] == y[g].max()) for g in grp]))
    M, out = {}, {"positions": {n: len(np.unique(D[n + "_p"])) for n in L}, "random move top-1": float(np.mean([1 / len(g) for g in grp]))}
    m, s = X.mean(0), X.std(0) + 1e-6
    for w in W:
        y = Y["dev"][w]
        for k in (4, 8, 16, 32, 64, 256): t = cart(k).fit(X, y); M[w, f"tree {k}"] = t.predict; out.setdefault("text", {}).update({w: export_text(t, feature_names=MOVE_NAMES, decimals=1, max_depth=20)} if k == 16 else {})
        l = Ridge(1.).fit((X - m) / s, y); M[w, "linear"] = lambda Z, l=l: l.predict((Z - m) / s); M[w, "boosted"] = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(X, y).predict
        ys = np.concatenate([rng.permutation(g) for g in np.split(y, np.flatnonzero(p[1:] != p[:-1]) + 1)]); M[w, "tree 16, moves shuffled"] = cart(16).fit(X, ys).predict
    y = Y["dev"]["9M"]; pool = (D["dev_edit_X"], Y["dev_edit"]["9M"], np.ones(len(D["dev_edit_X"]))); ix = rng.permutation(len(X))[:60000]
    for n, q in (("TREPAN 16, no queries", None), ("TREPAN 16", pool)): t = Trepan(16).fit(X[ix], y[ix], None, q); M["9M", n] = t.predict; out["text"][n] = t.text(MOVE_NAMES); k = t.literals() + 1
    M["9M", "tree, equal conditions"] = cart(k).fit(X, y).predict; out["TREPAN conditions"] = k - 1
    Q = {k: f(Xt) for k, f in M.items()}; out["models"] = {f"{w} | {n}": {f"top-1 with {o}": round(top1(q, o), 4) for o in W} | {f"order with {o}": round(order(q, o), 4) for o in W} | {"R2": round(r2(Y["test"][w], q), 4)} for (w, n), q in Q.items()}
    out["oracles against each other"] = {f"{a} vs {b}": [round(top1(L["test"][a], b), 4), round(order(L["test"][a], b), 4)] for a, b in (("9M", "1M"), ("9M", "SF"), ("1M", "SF"))}; print(json.dumps({k: v for k, v in out.items() if k != "text"}, indent=0), flush=True)
    # specificity: pairs the two oracles order oppositely
    a9, a1, sf = L["test"]["9M"], L["test"]["1M"], D["test_sf"]; d9, d1, ds = a9[I] - a9[J], a1[I] - a1[J], sf[I] - sf[J]; big = np.log(.05); seen = (np.maximum(a9[I], a9[J]) >= big); seen1 = np.maximum(a1[I], a1[J]) >= big
    conf = {"9M against 1M": (d9 * d1 < 0) & (abs(d9) >= .7) & (abs(d1) >= .7) & (seen | seen1), "9M against Stockfish": (d9 * ds < 0) & (abs(d9) >= .7) & (abs(ds) >= .05) & seen}
    out["specificity"] = {}
    for c, k in conf.items():
        k = np.flatnonzero(k); r = {"pairs": len(k), "positions": len(set(pt[I[k]]))}
        for (w, n), q in Q.items():
            if n not in ("tree 16", "tree 64", "boosted", "linear", "TREPAN 16"): continue
            e = np.sign(q[I[k]] - q[J[k]]) * np.sign(d9[k]); z = e != 0; pos = pt[I[k]][z]; h = (e[z] > 0).astype(float); u, inv = np.unique(pos, return_inverse=True); S_, N_ = np.bincount(inv, h), np.bincount(inv); b = np.random.default_rng(1).integers(0, len(u), (1000, len(u))); ci = np.quantile(S_[b].sum(1) / N_[b].sum(1), (.025, .975)); r[f"{w} | {n} sides with the 9M"] = [round(float(h.mean()), 3), *[round(float(x), 3) for x in ci], "decided " + str(round(float(z.mean()), 2))]
        out["specificity"][c] = r
    # contrast trees
    out["contrast"] = {}
    for o in ("1M", "SF"):
        y, yt = Y["dev"]["9M"] - Y["dev"][o], Y["test"]["9M"] - Y["test"][o]; r = {}
        for n, f in (("tree 16", cart(16)), ("tree 64", cart(64)), ("boosted", HistGradientBoostingRegressor(max_iter=300, random_state=0)), ("tree 16, target shuffled", None)):
            f_ = (f or cart(16)).fit(X, y if f else rng.permutation(y)); r[n] = round(r2(yt, f_.predict(Xt)), 4)
            if n == "tree 16": out["text"][f"9M minus {o}"] = export_text(f_, feature_names=MOVE_NAMES, decimals=1, max_depth=20)
        out["contrast"][f"9M minus {o}"] = r
    # edits: change in the gap between the network's top move and its other top-five moves
    n = "test_edit"; key = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(D[n + "_p"], D[n + "_m"]))}; P = []
    for g in grp:
        if pt[g[0]] >= len(D["test_edit_sq"]) or D["test_edit_sq"][pt[g[0]]] < 0: continue
        o = g[np.argsort(-a9[g])][:5]; e = [key.get((int(pt[i]), int(D["test_m"][i]))) for i in o]; P += [(o[0], i, e[0], x) for i, x in zip(o[1:], e[1:]) if e[0] is not None and x is not None]
    A, B, Ae, Be = np.array(P).T; act = (Y[n]["9M"][Ae] - Y[n]["9M"][Be]) - (Y["test"]["9M"][A] - Y["test"]["9M"][B]); ct = lambda f: (f(D[n + "_X"][Ae]) - f(D[n + "_X"][Be])) - (f(Xt[A]) - f(Xt[B]))
    out["edits"] = {"pairs": len(P)}
    for k in (("9M", "tree 16"), ("9M", "TREPAN 16"), ("9M", "tree 64"), ("9M", "boosted"), ("1M", "tree 16"), ("SF", "tree 16")): c = ct(M[k]); z = c != 0; out["edits"][" | ".join(k)] = {"correlation": round(float(np.corrcoef(c, act)[0, 1]), 3), "tree predicts a change": round(float(z.mean()), 3), "correlation where it does": round(float(np.corrcoef(c[z], act[z])[0, 1]), 3)}
    # stability
    T = []; g = np.split(np.arange(len(p)), np.flatnonzero(p[1:] != p[:-1]) + 1); n = len(g)
    for _ in range(10): q = np.concatenate([g[i] for i in rng.integers(0, n, n)]); T.append(cart(16).fit(X[q], Y["dev"]["9M"][q]))
    S = [set(int(f) for f in t.tree_.feature if f >= 0) for t in T]; pr = [(a, b) for a in range(10) for b in range(a)]; Z = np.stack([t.predict(Xt) for t in T]); out["stability"] = {"root facts": [MOVE_NAMES[t.tree_.feature[0]] for t in T], "overlap of facts (Jaccard)": round(float(np.mean([len(S[a] & S[b]) / len(S[a] | S[b]) for a, b in pr])), 3), "correlation of predictions": round(float(np.mean([np.corrcoef(Z[a], Z[b])[0, 1] for a, b in pr])), 3)}
    return out

if __name__ == "__main__":
    if sys.argv[1] == "data": data(sys.argv[2])
    else: r = fit(sys.argv[2]); json.dump(r, open(sys.argv[3], "w"), indent=1); print(json.dumps({k: r[k] for k in ("specificity", "contrast", "edits", "stability")}, indent=0))
