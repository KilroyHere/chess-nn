"""A18: how the network weighs quiet replies: strength, where the danger is held, which parts carry it. CPU, a few minutes.

    PYTHONPATH=. python tools/quiet_test.py weights/n9_full_ema experiments/interp/quiet_test_n9 experiments/interp/reply_circuit_n9.json [threads]
"""
import sys
code = open("tools/reply_circuit.py").read(); argv = sys.argv[:]; sys.argv = [argv[0], argv[1], argv[2], argv[4] if len(argv) > 4 else "4"]
exec(code[code.index("import json"):code.index("D = [d for d in map")]); src, out = argv[1:3]; old = json.load(open(argv[3]))["order"]
D = [json.loads(x) for x in open("experiments/interp/quiet_edits.jsonl")]
S = {(k, sp): Set([d for d in D if d["kind"] == k and d["split"] == sp]) for k in ("quiet", "forcing") for sp in ("find", "test")}; res = {"model": src, "cases": {f"{k} {sp}": s.n for (k, sp), s in S.items()}}; log(res["cases"])
QF, QT, FF, FT = S["quiet", "find"], S["quiet", "test"], S["forcing", "find"], S["forcing", "test"]
def bs(v): v = np.asarray(v, float); return [round(float(v.mean()), 3), *np.percentile(v[rng.integers(0, len(v), (2000, len(v)))].mean(1), [2.5, 97.5]).round(3).tolist()]
def polc(s):  # control board
    e = [encode_fen(d["control"]) for d in s.D]; b, a = torch.tensor(np.stack([x[0] for x in e]).astype(np.int64)), torch.tensor([[int(x[1]), int(x[2])] for x in e]); return np.concatenate([s.sc(hk.run(b[i:i+140], a[i:i+140]).pol, i) for i in range(0, s.n, 140)])

# 1. strength per point of win probability
r = res["1 M's logit, rescue - control"] = {}; W_ = {}
for (k, sp), s in S.items():
    d = s.v["r"] - polc(s); g = np.array([x["wp"][1] - x["wp"][2] for x in s.D]); W_[k, sp] = (d, g); r[f"{k} {sp}"] = {"logits": bs(d), "rises in": bs(d > 0), "win probability gained": round(float(g.mean()), 3), "logits per win probability": ci(d, g)}
def ratio(a, b): f = lambda i, j: (a[0][i].sum() / a[1][i].sum()) / (b[0][j].sum() / b[1][j].sum()); n, m = len(a[0]), len(b[0]); return [round(float(f(np.arange(n), np.arange(m))), 3), *np.percentile([f(rng.integers(0, n, n), rng.integers(0, m, m)) for _ in range(2000)], [2.5, 97.5]).round(3).tolist()]
r["quiet / forcing, test"] = ratio(W_["quiet", "test"], W_["forcing", "test"]); r["quiet / forcing, find"] = ratio(W_["quiet", "find"], W_["forcing", "find"])
for n, f in (("a threat (passing costs >= 0.1)", lambda d: d.get("w_if_pass") is not None and d["w_after_R"] - d["w_if_pass"] >= .1), ("not a threat", lambda d: d.get("w_if_pass") is not None and d["w_after_R"] - d["w_if_pass"] < .1)):
    a, g = (np.concatenate([W_["quiet", sp][j][[bool(f(d)) for d in S["quiet", sp].D]] for sp in ("find", "test")]) for j in (0, 1)); r["quiet, all rows, " + n] = {"n": len(a), "logits per win probability": ci(a, g), "rises in": bs(a > 0)}
log("1", json.dumps(r))

# 2. where: one square's original content back in the rescue run, drop in M's logit
def others(s):
    o = []
    for d in s.D:
        used = {d["M"] % 64, d["M"] // 64, d["R"] % 64, d["R"] // 64, d["x"], d["xr"], *((d["F"] % 64, d["F"] // 64) if d["F"] is not None else ())}; c = [q for q in chess.Board(d["fen"]).piece_map() if q not in used]; o.append(int(rng.choice(c)) if c else d["B"] % 64)
    return torch.tensor(o)
for s in S.values():
    s.has = np.array([d["F"] is not None and d["F"] % 64 not in (d["R"] % 64, d["R"] // 64, d["M"] % 64, d["M"] // 64) for d in s.D]); s.V = torch.tensor([d["F"] % 64 if h else d["R"] % 64 for d, h in zip(s.D, s.has)]); s.O = others(s)
    s.G = {"R lands": s.Rt, "R starts": s.Rf, "victim (F lands)": s.V, "M lands": s.Mt, "M starts": s.Mf, "other piece": s.O, "edited piece, before": torch.tensor([d["x"] for d in s.D]), "edited piece, after": torch.tensor([d["xr"] for d in s.D])}
res["2 one square restored after a layer: drop in M's logit (test)"] = {}; P2 = {}
for k in ("quiet", "forcing"):
    s = S[k, "test"]; t = res["2 one square restored after a layer: drop in M's logit (test)"][k] = {"all squares (whole difference)": bs(s.tot)}
    for g, z in s.G.items():
        m = s.has if g.startswith("victim") else np.ones(s.n, bool); t[g] = {}
        for l in ((0, 2, 4, 5, 6, 7, 8, 10, 12) if L == 13 else (0, 2, 4, 6, 7, 8, 9, 11, 13)): v = s.v["r"] - s.go(resid={l: [(z, s.pre["o"][l + 1][s.ar, z])]}); P2[k, g, l] = v; t[g][f"L{l+1}"] = bs(v[m])
    a = s.v["r"] - s.go(resid={LW: [(s.Rt, s.pre["o"][LW + 1][s.ar, s.Rt]), (s.V, s.pre["o"][LW + 1][s.ar, s.V])]}); t["R lands + victim"] = {f"L{LW+1}": bs(a[s.has])}; log("2", k, json.dumps(t))

# 3. same circuit?
name = lambda c: f"L{c[0]+1}.{'MLP' if c[1] < 0 else c[1]+1}" + (f"@{c[2]}" if len(c) > 2 else "")
def nodes(s, cs): return dict(heads=[(c[0], c[1], "Rt", s.h["o"]["Rt"][c[0]][:, c[1]]) for c in cs if c[1] >= 0], mlps=[(c[0], "Rt", s.m["o"]["Rt"][c[0]]) for c in cs if c[1] < 0])
allR = {s: s.v["r"] - s.go(resid={LW: [(s.Rt, s.pre["o"][LW + 1][s.ar, s.Rt])]}) for s in S.values()}; cw = [(l, h) for l in range(LW + 1) for h in range(-1, H)]; cm = [(l, h, q) for l in range(LW, L) for h in range(H) for q in ("Mt", "Mf")]
E = {s: s.edges() for s in S.values()}; ed = lambda s, cs: s.go(heads=[(l, h, q, E[s][q][l][:, h]) for l, h, q in cs]); allE = {s: s.v["r"] - ed(s, [(l, h, q) for l in range(L) for h in range(H) for q in ("Mt", "Mf")]) for s in S.values()}
r = res["3 circuit"] = {"R-to effect, logits": {f"{k} {sp}": bs(allR[s]) for (k, sp), s in S.items()}, "R-to edges into M's squares, logits": {f"{k} {sp}": bs(allE[s]) for (k, sp), s in S.items()}}
for t, cand, run, ref, o, k in (("writers", cw, lambda s, cs: s.go(**nodes(s, cs)), allR, [tuple(c) for c in old["writers"][:12]], 12), ("movers", cm, ed, allE, [tuple(c) for c in old["movers"][:8]], 8)):
    one = {c: float((QF.v["r"] - run(QF, [c])).sum() / ref[QF].sum()) for c in cand}; rk = sorted(cand, key=lambda c: -one[c]); rest = [c for c in cand if c not in o and c not in rk[:k]]; log(t, "ranked")
    r[t] = {"A16's set": [name(c) for c in o], "chosen on quiet find cases": {name(c): round(one[c], 3) for c in rk[:k]}, "shared": len(set(o) & set(rk[:k])), "share on quiet test": {"A16's set": ci(QT.v["r"] - run(QT, o), ref[QT]), "quiet-chosen set": ci(QT.v["r"] - run(QT, rk[:k]), ref[QT]), "random sets, mean": round(float(np.mean([(QT.v["r"] - run(QT, [rest[j] for j in rng.permutation(len(rest))[:k]])).sum() / ref[QT].sum() for _ in range(5)])), 3)}, "share on forcing test": {"A16's set": ci(FT.v["r"] - run(FT, o), ref[FT]), "quiet-chosen set": ci(FT.v["r"] - run(FT, rk[:k]), ref[FT])}}; log("3", t, json.dumps(r[t]))

# 4. one move later: does the network, as the opponent, play R?
r = res["4 the network as the opponent after M"] = {}
for (k, sp), s in S.items():
    B_, ix, lgl = [], [], []
    for d in s.D:
        b = chess.Board(d["fen"]); m = chess.Move(d["M"] // 64, d["M"] % 64)
        if b.piece_type_at(m.from_square) == 1 and m.to_square > 55: m.promotion = 5
        b.push(m); b = b.mirror(); b.ep_square = b.ep_square if b.has_legal_en_passant() else None; B_.append(encode_fen(b.fen())); f, t = d["R"] // 64 ^ 56, d["R"] % 64 ^ 56; ix.append(f * 64 + t); lgl.append([x.from_square * 64 + x.to_square for x in b.legal_moves])
    p = torch.cat([hk.run(torch.tensor(np.stack([x[0] for x in B_[i:i+140]]).astype(np.int64)), torch.tensor([[int(x[1]), int(x[2])] for x in B_[i:i+140]])).pol for i in range(0, s.n, 140)]); pr, top = [], []
    for j in range(s.n): q = torch.softmax(p[j, lgl[j]].double(), 0); a = lgl[j].index(ix[j]); pr.append(float(q[a])); top.append(int(q.argmax()) == a)
    s.know = np.array(top); r[f"{k} {sp}"] = {"R is its top move": bs(top), "probability of R": bs(pr)}
for k in ("quiet", "forcing"):
    a, g, w = (np.concatenate([x[sp] for sp in ("find", "test")]) for x in ({sp: W_[k, sp][0] for sp in ("find", "test")}, {sp: W_[k, sp][1] for sp in ("find", "test")}, {sp: S[k, sp].know for sp in ("find", "test")})); r[f"{k}: logits per win probability when it would find R / would not"] = [ci(a[w], g[w]), ci(a[~w], g[~w]), int(w.sum()), int((~w).sum())]
log("4", json.dumps(r)); json.dump(res, open(out + ".json", "w"), indent=1)
