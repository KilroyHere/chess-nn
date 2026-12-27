"""A17, follow-up chosen after the main result: which heads give M and T different messages, and through which part of the message? CPU, ~1 min.

    PYTHONPATH=. python tools/per_move_heads.py weights/n9_full_ema experiments/interp/per_move_heads_n9 [threads]
"""
import contextlib, io, sys
NO_SAVE = True
with contextlib.redirect_stdout(io.StringIO()): exec(open("tools/per_move.py").read().split("import sys\n", 1)[1])
from pt.relations import NAMES as REL
from tools.hooked import REL_IDX
hs = [(l, h) for l in range(LW, L) for h in range(H)]; SW = {"Tt": "Mt", "Mt": "Tt"}; res = {"model": src}
# every message split in two: what comes from R-to itself, and what R-to displaces (attention taken from or given back to other squares)
for s in S.values():
    rel = relations(s.b["r"][0], hk.geom).float(); s.part = {k: {q: [] for q in TO} for k in ("from R-to", "displaced")}; s.at = {k: {q: [] for q in TO} for k in "or"}; s.rel = rel
    for l, bl in enumerate(hk.m.blocks):
        x = s.pre["r"][l]; y = x.clone(); y[s.ar, s.Rt] = s.pre["o"][l][s.ar, s.Rt]; acc = {(k, q): [] for k in ("a", "b", "o", "r") for q in TO}
        for i in range(0, s.n, 140):
            f = lambda z: bl.qkv(bl.n1(z[i:i+140])).reshape(-1, 64, 3, H, HD).permute(2, 0, 3, 1, 4); q0, k0, v0 = f(x); _, k1, v1 = f(y); q0 = bl.qn(q0); b_ = bl.rel.reshape(H, 225)[:, REL_IDX].reshape(1, H, 64, 64) + (bl.rel_graph_bias(q0, rel[i:i+140]) if bl.rk is not None else 0)
            P = [torch.softmax(q0 @ bl.kn(k).transpose(-1, -2) * HD**-.5 + b_, -1) for k in (k0, k1)]; j = torch.arange(len(q0)); Rt = s.Rt[i:i+140]
            for q in TO:
                z = s.sq[q][i:i+140]; p0, p1 = P[0][j, :, z], P[1][j, :, z]; a0, a1 = p0[j, :, Rt], p1[j, :, Rt]; r_ = a1[..., None] * v1[j, :, Rt] - a0[..., None] * v0[j, :, Rt]; d = p1 - p0; d[j, :, Rt] = 0
                acc["a", q].append(r_); acc["b", q].append(torch.einsum("bhk,bhkd->bhd", d, v0)); acc["o", q].append(a1); acc["r", q].append(a0)
        for q in TO: s.part["from R-to"][q].append(torch.cat(acc["a", q])); s.part["displaced"][q].append(torch.cat(acc["b", q])); s.at["o"][q].append(torch.cat(acc["o", q])); s.at["r"][q].append(torch.cat(acc["r", q]))
    chk = max(float((s.part["from R-to"][q][l] + s.part["displaced"][q][l] - s.msg[q][l]).abs().max() / s.h["r"][q][l].abs().max()) for q in TO for l in range(L)); assert chk < 1e-3, chk
own = {q: q for q in TO}; gap = {}
for n, s in S.items():
    o = s.run(own); gap[n] = (o, lambda v, o=o: (v[:, 1] - o[:, 1]) + (o[:, 0] - v[:, 0])); full = gap[n][1](s.run(SW)); gap[n] += (full,)
    res[n] = {"cases": s.n, "gap closed by swapping all messages, share of selectivity": ci(full, o[:, 0] - o[:, 1]), "only this part of the message is sent": {k: three(s.run(own, use=v)) for k, v in s.part.items()}}
one = {c: float(gap["find"][1](S["find"].run(SW, pick={c})).sum() / gap["find"][2].sum()) for c in hs}; rk = sorted(hs, key=lambda c: -one[c]); nm = lambda c: f"L{c[0]+1}.{c[1]+1}"; res["heads ranked on find, share of the swap effect"] = {nm(c): round(one[c], 3) for c in rk[:12]}
for n, s in S.items(): res[n]["top heads swapped together"] = {k: ci(gap[n][1](s.run(SW, pick=set(rk[:k]))), gap[n][2]) for k in (1, 2, 4, 8, 12)}
s = S["test"]; rn = [rk[12:][j] for j in rng.permutation(len(rk) - 12)[:8]]; res["test"]["8 random other heads"] = ci(gap["test"][1](s.run(SW, pick=set(rn))), gap["test"][2])
res["attention to R-to, reply works, by the told relation between landing square and R-to"] = {}
al = lambda f: torch.cat([f(s) for s in S.values()])
hit = {q: al(lambda s: s.rel[s.ar, :, s.sq[q], s.Rt]) for q in TO}
for l, h in rk[:8]:
    m, t = (al(lambda s: s.at["o"][q][l][:, h]) for q in TO); m0, t0_ = (al(lambda s: s.at["r"][q][l][:, h]) for q in TO); a, g = torch.cat([m, t]), torch.cat([hit["Mt"], hit["Tt"]]); non = g.sum(1) == 0
    res["attention to R-to, reply works, by the told relation between landing square and R-to"][nm((l, h))] = {"M / T, reply works": [round(float(m.mean()), 3), round(float(t.mean()), 3)], "M / T, reply off": [round(float(m0.mean()), 3), round(float(t0_.mean()), 3)], "mean |M - T| per case": round(float((m - t).abs().mean()), 3), **{REL[j]: [round(float(a[g[:, j] > 0].mean()), 3), int((g[:, j] > 0).sum())] for j in range(10) if (g[:, j] > 0).sum() > 15}, "none": [round(float(a[non].mean()), 3), int(non.sum())]}
res["how often each relation holds, M / T"] = {REL[j]: [round(float(hit[q][:, j].mean()), 3) for q in TO] for j in range(10)}
json.dump(res, open(out + ".json", "w"), indent=1)
for k, v in res.items():
    if isinstance(v, dict): print("==", k); [print("  ", a, json.dumps(b)) for a, b in v.items()]
