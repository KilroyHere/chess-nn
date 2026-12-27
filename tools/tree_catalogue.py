"""Tree, then targeted edits, for every described layer-8 feature. Design: experiments/trees/DESIGN_T2.md

    PYTHONPATH=. python tools/tree_catalogue.py boards DATA.npz MORE.npz            4,000 further test boards
    PYTHONPATH=. OMP_NUM_THREADS=1 python tools/tree_catalogue.py edits DATA.npz MORE.npz CENSUS.json JOBS.pkl
    PYTHONPATH=. python tools/tree_catalogue.py run DATA.npz JOBS.pkl CENSUS.json OUT.json
"""
import json, pickle, sys, time
import numpy as np
import tools.tree_features as T
from tools.hooked import Val, board_of, splits
from tools.tree_feats import N_PIECE_FACTS, VAL, square_facts

PIECES = set(range(N_PIECE_FACTS))

def coder():
    import torch
    from tools.hooked import Hooked
    torch.set_num_threads(4); torch.set_grad_enabled(False); hk = Hooked("weights/n9_full_ema"); Z = torch.load("experiments/interp/sae/L8.pt", weights_only=False); W, be, bd, mu, sd = (Z[k].detach().float() for k in ("enc_w", "enc_b", "b_dec", "mu", "sd"))
    class Stop(Exception): pass
    def top(b, a, s=None):  # top-32 codes on all squares, or on square s of each board
        box = {}
        def g(x): box["x"] = x; raise Stop
        try: hk.run(torch.tensor(b), torch.tensor(a), resid_patch={(7, "post"): g})
        except Stop: pass
        x = box["x"] if s is None else box["x"][torch.arange(len(b)), torch.tensor(s)]
        v, i = torch.relu(((x - mu) / sd - bd) @ W.T + be).topk(32, -1); return i.numpy().astype(np.int16), v.numpy()
    return top

def boards(src, out):
    val = Val(); S = splits(len(val)); rows = np.random.default_rng(9).permutation(np.setdiff1d(S["test"], np.load(src)["test_rows"]))[:4000]; top = coder(); b, a = val.boards[rows], val.aux[rows]
    P = [top(b[i:i+200], a[i:i+200]) for i in range(0, len(b), 200)]; np.savez(out, rows=rows, b=b, a=a, i=np.concatenate([p[0] for p in P]), v=np.concatenate([p[1] for p in P]))

def path(t):
    """Conditions (fact, threshold, wanted side) on the way to the highest leaf."""
    q = t.tree_; best = max((i for i in range(q.node_count) if q.feature[i] < 0), key=lambda i: q.value[i].item()); par = {}
    for i in range(q.node_count):
        if q.feature[i] >= 0: par[q.children_left[i]] = (i, False); par[q.children_right[i]] = (i, True)
    out = []
    while best in par: best, side = par[best]; out.append((int(q.feature[best]), float(q.threshold[best]), side))
    return out[::-1]

def one(f, r2, M, XM, names):
    y = T.act("dev", f); ix, w = T.sample(y, np.random.default_rng(f)); t = T.cart(8).fit(T.G["X_dev"][ix], y[ix], w); C = path(t); txt = lambda c: f"{names[c[0]]} {'>' if c[2] else '<='} {c[1]:.1f}"
    e = {"feature": int(f), "R2": round(r2, 3), "path to the highest leaf": [txt(c) for c in C], "root is a piece fact": C[0][0] in PIECES, "conditions": []}; jobs = []
    a = np.where(M["i"] == f, M["v"], 0).sum(-1); on = a > 0
    if on.sum() < 10: return e, jobs
    hold = lambda V, cs: np.all([(V[..., j] > c) == s for j, c, s in cs], 0) if cs else np.ones(V.shape[:-1], bool); ok = np.random.default_rng(f).permutation(np.argwhere((a >= np.quantile(a[on], .75)) & hold(XM, C)))
    test = []  # a fact can appear twice on a path: test it once, by its last (tightest) threshold
    for k, c in enumerate(C):
        if c[0] not in PIECES and not any(d[0] == c[0] and d[2] == c[2] for d in C[k+1:]): test.append((k, c))
    n, seen = {k: 0 for k, _ in test}, {k: set() for k, _ in test}
    for r, s in ok[:150]:
        if all(v >= 40 for v in n.values()): break
        B, A = M["b"][r], M["a"][r]; P = np.array([p for p in np.flatnonzero((B > 0) & (B != 6) & (B != 12)) if p != s])
        if len(P) < 2 or all(r in seen[k] or n[k] >= 40 for k in n): continue
        E = np.repeat(B[None], len(P), 0); E[np.arange(len(P)), P] = 0; X_ = np.repeat(A[None], len(P), 0); X_[:, 1] = 0
        for bit, q in ((1, 7), (2, 0), (4, 63), (8, 56)): X_[P == q, 0] &= ~bit
        V = square_facts(E, X_)[0][:, s]; keep = hold(V, C); own = B[P] < 7; val = VAL[B[P]]; pr = t.predict(V); p0 = t.predict(XM[r, s][None])[0]; legal = {}
        good = lambda i: legal.setdefault(i, board_of(E[i], X_[i]).is_valid())
        for k, c in test:
            if n[k] >= 40 or r in seen[k]: continue
            before = [d for d in C[:k] if d[0] != c[0]]  # a later condition only counts if the earlier ones stay true
            for i in np.flatnonzero(((V[:, c[0]] > c[1]) != c[2]) & hold(V, before)):
                q = [j for j in np.flatnonzero(keep & (own == own[i])) if good(j)] if good(i) else []
                if not q: continue
                j = min(q, key=lambda j: abs(val[j] - val[i])); seen[k].add(r); n[k] += 1
                jobs.append((int(f), k, int(s), float(a[r, s]), E[i], X_[i], E[j], X_[j], pr[i] / p0, pr[j] / p0, abs(val[i] - val[j]))); break
    e["conditions"] = [{"k": k, "text": txt(c), "root": k == 0, "boards": n[k]} for k, c in test]; return e, jobs

def edits(src, more, census, out):
    from joblib import Parallel, delayed
    T.load(src); M = dict(np.load(more)); XM, names = square_facts(M["b"], M["a"]); R = [r for r in json.load(open(census))["features"] if r.get("tree 8", {}).get("R2", 0) >= .5]; G = T.G; print(len(R), "described", flush=True)
    global work
    import multiprocessing as mp
    def work(r): return one(r["feature"], r["tree 8"]["R2"], M, XM, names)
    with mp.get_context("fork").Pool(4) as p: Q = p.map(work, R, chunksize=4)
    pickle.dump(Q, open(out, "wb")); print(sum(len(j) for _, j in Q), "edit pairs", flush=True)

def run(src, jobs, census, out):
    Q = pickle.load(open(jobs, "rb")); J = [j for _, js in Q for j in js]; col = lambda k: np.array([j[k] for j in J]); f, k_, s, y0 = col(0), col(1), col(2), col(3); top = coder(); left = []
    for b, a in ((4, 5), (6, 7)):
        b, a, L = np.stack([j[b] for j in J]), np.stack([j[a] for j in J]), []
        for i in range(0, len(b), 200): I, V = top(b[i:i+200], a[i:i+200], s[i:i+200]); L.append(np.where(I == f[i:i+200, None], V, 0).sum(1))
        left.append(np.concatenate(L))
    old = {r["feature"] for r in json.load(open(census))["features"][:400]} | set(T.U.values())
    for e, _ in Q:
        e["fresh"] = e["feature"] not in old
        for c in e["conditions"]:
            m = (f == e["feature"]) & (k_ == c["k"]); c["testable"] = bool(m.sum() >= 10)
            if c["testable"]: z = y0[m].sum(); c |= {"left after the flip": round(float(left[0][m].sum() / z), 3), "left after the control": round(float(left[1][m].sum() / z), 3), "tree predicts left (flip, control)": [round(float(col(q)[m].mean()), 3) for q in (8, 9)], "value gap of the control": round(float(col(10)[m].mean()), 2)}; c["drives"] = c["left after the control"] - c["left after the flip"] >= .5; c["tree says it matters"] = c["tree predicts left (flip, control)"][1] - c["tree predicts left (flip, control)"][0] >= .5
        t = [c for c in e["conditions"] if c["testable"] and c["tree says it matters"]]; e["verdict"] = "not testable" if not t else "checked" if all(c["drives"] for c in t) else "refuted"
    json.dump([e for e, _ in Q], open(out, "w"), indent=1)
    import collections
    for n, E in (("fresh", [e for e, _ in Q if e["fresh"]]), ("all", [e for e, _ in Q])):
        rt = [c for e in E for c in e["conditions"] if c["root"] and c["testable"]]; nr = [c for e in E for c in e["conditions"] if not c["root"] and c["testable"] and c["tree says it matters"]]; rng = np.random.default_rng(0); d = np.array([c["drives"] for c in rt], float); md = lambda C, q: round(float(np.median([c[q] for c in C])), 3)
        print(n, len(E), "described | verdicts", dict(collections.Counter(e["verdict"] for e in E)), "| roots testable", len(rt), "drive", round(d.mean(), 3), np.quantile(rng.choice(d, (2000, len(d))).mean(1), (.025, .975)).round(3), "median left flip/control", md(rt, "left after the flip"), md(rt, "left after the control"), "| later conditions that matter", len(nr), "drive", round(float(np.mean([c["drives"] for c in nr])), 3) if nr else None, "| control value gap", md(rt, "value gap of the control"))

if __name__ == "__main__": {"boards": boards, "edits": edits, "run": run}[sys.argv[1]](*sys.argv[2:])
