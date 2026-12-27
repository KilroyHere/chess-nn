"""A16: which heads and MLPs build, move and use the opponent's-reply signal. CPU.

    PYTHONPATH=. python tools/reply_circuit.py weights/n9_full_ema experiments/interp/reply_circuit_n9 [threads]
"""
import json, sys, time
import chess, numpy as np, torch
from pawn.board import encode_fen
from pt.relations import relations
from tools.hooked import Hooked
torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 4); torch.set_grad_enabled(False); src, out = sys.argv[1:3]; hk = Hooked(src); L, H, HD = hk.L, hk.H, hk.HD; rng = np.random.default_rng(16); t0 = time.time(); log = lambda *a: print(f"{time.time()-t0:4.0f}s", *a, flush=True)
LW = 6 if L == 13 else 8  # layer after which R-to carries most (0-based)

class Set:
    """cases with cached activations of the original (o) and rescue (r) runs"""
    def __init__(s, D):
        ref = [sorted((set.intersection(*[{m.from_square * 64 + m.to_square for m in chess.Board(d[k]).legal_moves} for k in ("fen", "rescue")])) - {d["M"], d["B"], d.get("T")}) for d in D]; keep = [i for i, r in enumerate(ref) if r]; D = [D[i] for i in keep]; s.D, s.n = D, len(D)
        s.ref = torch.zeros(s.n, 4096); [s.ref[j].index_fill_(0, torch.tensor(ref[i]), 1.) for j, i in enumerate(keep)]; s.ref /= s.ref.sum(1, keepdim=True); s.M = torch.tensor([d["M"] for d in D]); s.Rt = torch.tensor([d["R"] % 64 for d in D]); s.Rf = torch.tensor([d["R"] // 64 for d in D]); s.Mt, s.Mf = s.M % 64, s.M // 64; s.T = torch.tensor([d.get("T", d["M"]) for d in D]); s.Tt = s.T % 64; s.ar = torch.arange(s.n)
        def enc(k): e = [encode_fen(d[k]) for d in D]; return torch.tensor(np.stack([x[0] for x in e]).astype(np.int64)), torch.tensor([[int(x[1]), int(x[2])] for x in e])
        s.b = {"o": enc("fen"), "r": enc("rescue")}; s.pre, s.h, s.m, s.v = {}, {}, {}, {}
        for k in "or":
            os_ = [hk.run(s.b[k][0][i:i+140], s.b[k][1][i:i+140], keep=("resid", "heads", "mlp_out")) for i in range(0, s.n, 140)]
            s.pre[k] = [torch.cat([o.resid["emb" if l == 0 else (l - 1, "post")] for o in os_]) for l in range(L)] + [torch.cat([o.resid[(L - 1, "post")] for o in os_])]
            sq = {"Rt": s.Rt, "Mt": s.Mt, "Mf": s.Mf, "Tt": s.Tt}; s.h[k] = {q: [torch.cat([o.heads[l] for o in os_])[s.ar, :, z] for l in range(L)] for q, z in sq.items()}; s.m[k] = {q: [torch.cat([o.mlp_out[l] for o in os_])[s.ar, z] for l in range(L)] for q, z in sq.items()}; s.v[k] = s.sc(torch.cat([o.pol for o in os_]))
        s.sq = sq; s.tot = s.v["r"] - s.v["o"]
    def sc(s, p, i=0): j = slice(i, i + len(p)); return (p[torch.arange(len(p)), s.M[j]] - (p * s.ref[j]).sum(1)).double().numpy()
    def pair(s, p, i=0): j = slice(i, i + len(p)); q = torch.arange(len(p)); return torch.stack([p[q, s.M[j]], p[q, s.T[j]]], 1).double().numpy()  # raw logits of M and its twin
    def edges(s, base="r", src_="o", qs=("Mt", "Mf")):
        """head outputs at M-to / M-from when only R-to's residual (what the head reads there) comes from the other run; relations of the rescue board"""
        E = {q: [] for q in qs}; rel = relations(s.b["r"][0], hk.geom).float() if hk.geom is not None else None
        for l, bl in enumerate(hk.m.blocks):
            x = s.pre[base][l].clone(); x[s.ar, s.Rt] = s.pre[src_][l][s.ar, s.Rt]; a = []
            for i in range(0, s.n, 140):
                q, k, v = bl.qkv(bl.n1(x[i:i+140])).reshape(-1, 64, 3, H, HD).permute(2, 0, 3, 1, 4); q0 = bl.qkv(bl.n1(s.pre[base][l][i:i+140])).reshape(-1, 64, 3, H, HD).permute(2, 0, 3, 1, 4)[0]; q, k = bl.qn(q0), bl.kn(k); z = q @ k.transpose(-1, -2) * HD**-.5
                if bl.rel is not None:
                    from tools.hooked import REL_IDX
                    z = z + bl.rel.reshape(H, 225)[:, REL_IDX].reshape(1, H, 64, 64)
                if bl.rk is not None: z = z + bl.rel_graph_bias(q, rel[i:i+140])
                a.append((torch.softmax(z, -1) @ v)[torch.arange(len(q)), :, :][..., :, :])
            a = torch.cat(a)
            for q in E: E[q].append(a[s.ar, :, s.sq[q]])
        return E
    def go(s, heads=(), mlps=(), resid=None, base="r", sc=None):
        """rescue run with heads [(l, h, square name, values (n, HD))], MLPs [(l, square name, values)] and resid {(l): [(square index tensor, values)]} overwritten; returns M's score"""
        o = []; hp, mp = {}, {}
        for l, h, q, v in heads: hp.setdefault((l, h), []).append((s.sq[q], v))
        for l, q, v in mlps: mp.setdefault(l, []).append((s.sq[q], v))
        for i in range(0, s.n, 140):
            def put(L_, i=i):
                def fn(x):
                    x = x.clone(); j = torch.arange(len(x))
                    for z, v in L_: x[j, z[i:i+140]] = v[i:i+140]
                    return x
                return fn
            r = hk.run(s.b[base][0][i:i+140], s.b[base][1][i:i+140], head_patch={k: put(v) for k, v in hp.items()}, mlp_patch={k: put(v) for k, v in mp.items()}, resid_patch={(l, "post"): put(v) for l, v in (resid or {}).items()}); o.append((sc or s.sc)(r.pol, i))
        return np.concatenate(o)
    def share(s, v, den=None): return float((s.v["r"] - v).sum() / (s.tot.sum() if den is None else den.sum()))
def ci(num, den, k=1000):
    n = len(num); f = lambda j: num[j].sum() / den[j].sum(); return [round(float(f(np.arange(n))), 3), *np.percentile([f(rng.integers(0, n, n)) for _ in range(k)], [2.5, 97.5]).round(3).tolist()]

D = [d for d in map(json.loads, open("experiments/interp/reply_edits.jsonl")) if d["class"] == "reply"]; p = rng.permutation(len(D)); A, B = Set([D[i] for i in sorted(p[:280])]), Set([D[i] for i in sorted(p[280:])]); F = Set([json.loads(x) for x in open("experiments/interp/deeper_twins.jsonl")]); log("cached", A.n, B.n, F.n, "mean rise", [round(float(s.tot.mean()), 2) for s in (A, B, F)])
name = lambda c: f"L{c[0]+1}.{'MLP' if c[1] < 0 else c[1]+1}" + (f"@{c[2]}" if len(c) > 2 else ""); res = {"model": src, "cases": [A.n, B.n, F.n], "mean rise of M": [round(float(s.tot.mean()), 3) for s in (A, B, F)]}
def nodes(s, cs, q=None): return dict(heads=[(c[0], c[1], q or c[2], s.h["o"][q or c[2]][c[0]][:, c[1]]) for c in cs if c[1] >= 0], mlps=[(c[0], q or c[2], s.m["o"][q or c[2]][c[0]]) for c in cs if c[1] < 0])
KS = (1, 2, 4, 6, 8, 12, 16, 24)
def stage(title, cand, run, ref, kmax):
    """rank on A; joint curve on B and F against `ref`; random sets with the same layers"""
    one = {c: float((A.v["r"] - run(A, [c])).sum() / ref[A].sum()) for c in cand}; order = sorted(cand, key=lambda c: -one[c]); r = {"parts": len(cand), "ranking on the first half": {name(c): round(one[c], 3) for c in order[:16]}, "joint share": {}}
    for k in KS:
        if k > len(cand): break
        r["joint share"][k] = {n: ci(s.v["r"] - run(s, order[:k]), ref[s]) for n, s in (("held out", B), ("fresh", F))}
    r["all parts"] = {n: ci(s.v["r"] - run(s, cand), ref[s]) for n, s in (("held out", B), ("fresh", F))}; rs = []
    for _ in range(12):
        c, used = [], set()
        for x in order[:kmax]:
            y = [z for z in cand if z[0] == x[0] and z not in used and z not in order[:kmax]] or [z for z in cand if z not in used and z not in order[:kmax]]; z = y[rng.integers(len(y))]; used.add(z); c.append(z)
        rs.append(float((B.v["r"] - run(B, c)).sum() / ref[B].sum()))
    r[f"random sets of {kmax}, held out: mean, max"] = [round(float(np.mean(rs)), 3), round(max(rs), 3)]; res[title] = r; log(title, json.dumps(r)); return order

# 1. writers at R-to
allR = {s: s.v["r"] - s.go(resid={LW: [(s.Rt, s.pre["o"][LW + 1][s.ar, s.Rt])]}) for s in (A, B, F)}; res["restoring R-to after the build-up, share of M's rise"] = {n: ci(allR[s], s.tot) for n, s in (("held out", B), ("fresh", F))}; log("R-to", res["restoring R-to after the build-up, share of M's rise"])
W = stage("1 writers at R-to (share of the R-to effect)", [(l, h) for l in range(LW + 1) for h in range(-1, H)], lambda s, cs: s.go(**nodes(s, cs, "Rt")), allR, 12)
# 2. movers: edges R-to -> M-to / M-from
E = {s: s.edges() for s in (A, B, F)}; ed = lambda s, cs: s.go(heads=[(l, h, q, E[s][q][l][:, h]) for l, h, q in cs]); cand = [(l, h, q) for l in range(L) for h in range(H) for q in ("Mt", "Mf")]; allE = {s: s.v["r"] - ed(s, cand) for s in (A, B, F)}; res["all R-to edges into M's squares, share of M's rise"] = {n: ci(allE[s], s.tot) for n, s in (("held out", B), ("fresh", F))}; log("edges", res["all R-to edges into M's squares, share of M's rise"])
V = stage("2 movers R-to -> M's squares (share of all edges)", cand, ed, allE, 8)
# 3. verdict: parts at M's squares from layer 8 on
allM = {s: s.v["r"] - s.go(resid={L - 1: [(s.Mt, s.pre["o"][L][s.ar, s.Mt]), (s.Mf, s.pre["o"][L][s.ar, s.Mf])]}) for s in (A, B, F)}; res["restoring M's two squares after the last layer, share of M's rise"] = {n: ci(allM[s], s.tot) for n, s in (("held out", B), ("fresh", F))}
T = stage("3 verdict at M's squares (share of restoring M's squares)", [(l, h, q) for l in range(7, L) for h in range(-1, H) for q in ("Mt", "Mf")], lambda s, cs: s.go(**nodes(s, cs)), allM, 8)
# rule 3: danger present at R-to, movers' edges held at rescue values
res["blocking"] = {}
for n, s in (("held out", B), ("fresh", F)):
    rs = {LW: [(s.Rt, s.pre["o"][LW + 1][s.ar, s.Rt])]}; keep = lambda cs: [(l, h, q, s.h["r"][q][l][:, h]) for l, h, q in cs if l > LW]; a = allR[s]; al = s.v["r"] - s.go(resid=rs, heads=keep(cand)); mv = s.v["r"] - s.go(resid=rs, heads=keep(V[:8])); rnd = [z for z in cand if z[0] > LW and z not in V[:8]]; rn = np.mean([s.v["r"] - s.go(resid=rs, heads=keep([rnd[j] for j in rng.permutation(len(rnd))[:8]])) for _ in range(4)], 0)
    res["blocking"][n] = {"R-to effect removed by holding every head at M's squares after the build-up": ci(a - al, a), "by holding the 8 movers": ci(a - mv, a), "by holding 8 random": ci(a - rn, a)}
log("blocking", json.dumps(res["blocking"])); res["order"] = {"writers": [list(map(int, c)) for c in W[:16]], "movers": [[int(c[0]), int(c[1]), c[2]] for c in V[:16]], "verdict": [[int(c[0]), int(c[1]), c[2]] for c in T[:16]]}; json.dump(res, open(out + ".json", "w"), indent=1)
