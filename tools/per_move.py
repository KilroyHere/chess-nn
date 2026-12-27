"""A17: where the reply's danger becomes specific to the move it punishes. CPU, ~1 min.

    PYTHONPATH=. python tools/per_move.py weights/n9_full_ema experiments/interp/per_move_n9 [threads]
"""
import sys
code = open("tools/reply_circuit.py").read(); exec(code[code.index("import json"):code.index("D = [d for d in map")])
src, out = sys.argv[1:3]; fresh = [json.loads(x) for x in open("experiments/interp/deeper_twins.jsonl")]
A = []
for d, t in zip([d for d in map(json.loads, open("experiments/interp/reply_edits.jsonl")) if d["class"] == "reply"], map(json.loads, open("experiments/interp/reply_twins.jsonl"))):
    assert d["row"] == t["row"]
    if t["same"]: A.append({**d, "T": t["same"][0]["m"]})
S = {"find": Set(A), "test": Set(fresh)}; res = {"model": src, "cases": {k: s.n for k, s in S.items()}}; TO = ("Mt", "Tt")
def bs(v): v = np.asarray(v, float); return [round(float(v.mean()), 3), *np.percentile(v[rng.integers(0, len(v), (2000, len(v)))].mean(1), [2.5, 97.5]).round(3).tolist()]
def three(d): return {"M": bs(d[:, 0]), "T": bs(d[:, 1]), "M - T": bs(d[:, 0] - d[:, 1])}
X = {}
for n, s in S.items():
    base = s.go(sc=s.pair); E = s.edges(qs=("Mt", "Mf", "Tt")); msg = {q: [E[q][l] - s.h["r"][q][l] for l in range(L)] for q in E}
    def run(m, hold_m=(), hold_h=(), pick=None, use=None, s=s, msg=msg, base=base):
        """m: {square that receives: square whose message it gets}; hold_m: MLP layers kept at rescue outputs at both landing squares; hold_h: heads there kept (message still added)"""
        hd = [(l, h, q, None) for q in m for l in range(L) for h in range(H)]
        def add(q, l, h): return (use or msg)[m[q] if pick is None or (l, h) in pick else q][l][:, h]
        # messages are added to whatever the head puts out now, so knock-on changes stay in
        hp = {}
        for l, h, q, _ in hd: hp.setdefault((l, h), []).append(q)
        mp = {l: [(s.sq[q], s.m["r"][q][l]) for q in TO] for l in hold_m}; o = []
        for i in range(0, s.n, 140):
            def fh(l, h, qs, i=i):
                def fn(x):
                    x = x.clone(); j = torch.arange(len(x))
                    for q in qs: z = s.sq[q][i:i+140]; x[j, z] = (s.h["r"][q][l][i:i+140, h] if l in hold_h else x[j, z]) + add(q, l, h)[i:i+140]
                    return x
                return fn
            def fm(L_, i=i):
                def fn(x):
                    x = x.clone(); j = torch.arange(len(x))
                    for z, v in L_: x[j, z[i:i+140]] = v[i:i+140]
                    return x
                return fn
            r = hk.run(s.b["r"][0][i:i+140], s.b["r"][1][i:i+140], head_patch={k: fh(*k, q) for k, q in hp.items()}, mlp_patch={k: fm(v) for k, v in mp.items()}); o.append(s.pair(r.pol, i))
        return base - np.concatenate(o)
    s.run = run; s.msg = msg; r = {}; own = {q: q for q in TO}
    whole = base - s.go(resid={LW: [(s.Rt, s.pre["o"][LW + 1][s.ar, s.Rt])]}, sc=s.pair); r["0 all of R-to restored: drop in logits"] = three(whole)
    a = {"landing squares": run(own), "from-square": run({"Mf": "Mf"}), "both": run({**own, "Mf": "Mf"})}; r["1 message into"] = {k: three(v) for k, v in a.items()}
    sw = run({"Mt": "Tt", "Tt": "Mt"}); o = a["landing squares"]; r["2 own message / swapped"] = {"M gets its own": bs(o[:, 0]), "M gets T's": bs(sw[:, 0]), "T gets its own": bs(o[:, 1]), "T gets M's": bs(sw[:, 1])}
    f = lambda j: sw[j, 1].mean() / o[j, 0].mean(); q = [f(rng.integers(0, s.n, s.n)) for _ in range(2000)]; r["2 T's drop / M's drop with the same message"] = [round(float(f(np.arange(s.n))), 3), *np.percentile(q, [2.5, 97.5]).round(3).tolist()]
    r["2 size of the message, T's / M's"] = round(float(np.mean([msg["Tt"][l].norm(dim=-1).sum(1).mean() / msg["Mt"][l].norm(dim=-1).sum(1).mean() for l in range(LW, L)])), 3)
    sel = o[:, 0] - o[:, 1]; rem = lambda x, sel=sel: ci(sel - (x[:, 0] - x[:, 1]), sel); r["3 held at the landing squares: share of selectivity removed"] = {}
    for k, kw in {"all MLPs": dict(hold_m=range(L)), "all heads (later re-reading)": dict(hold_h=range(L)), "both": dict(hold_m=range(L), hold_h=range(L))}.items(): x = run(own, **kw); r["3 held at the landing squares: share of selectivity removed"][k] = {"removed": rem(x), "left": three(x)}
    X[n] = (r, {l: rem(run(own, hold_m=[l]))[0] for l in range(LW, L)}, rem, own)
rank = sorted(X["find"][1], key=lambda l: -X["find"][1][l])
for n, s in S.items():
    r, one, rem, own = X[n]; r["4 one MLP layer held: share removed"] = {f"L{l+1}": v for l, v in one.items()}; r["4 top layers held together (ranked on find)"] = {"+".join(f"L{l+1}" for l in rank[:k]): rem(s.run(own, hold_m=rank[:k])) for k in (1, 2, 3)}; res[n] = r
if __name__ == "__main__" and not globals().get("NO_SAVE"): json.dump(res, open(out + ".json", "w"), indent=1)
for n in S: print("==", n, S[n].n); [print(" ", k, json.dumps(v)) for k, v in res[n].items()]
