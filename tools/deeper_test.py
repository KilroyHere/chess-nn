"""A15b: does the reply's effect stay on the move when no local-geometry hint separates it from its twin? (CPU, seconds)

    PYTHONPATH=. python tools/deeper_test.py weights/n9_full_ema experiments/interp/deeper_test_n9 [threads]
"""
import json, sys
import chess, numpy as np, torch
from pawn.board import encode_fen
from tools.hooked import Hooked
torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 4); src, out = sys.argv[1:3]; hk = Hooked(src); L = hk.L; rng = np.random.default_rng(0)
D = sorted(map(json.loads, open("experiments/interp/deeper_twins.jsonl")), key=lambda d: d["row"]); KEY = ("fen", "rescue", "control"); ref = []
for d in D: ref.append(sorted(set.intersection(*[{m.from_square * 64 + m.to_square for m in chess.Board(d[k]).legal_moves} for k in KEY]) - {d["M"], d["B"], d["T"]}))
D, ref = zip(*[(d, r) for d, r in zip(D, ref) if r]); N = len(D); ar = torch.arange(N)
def enc(k): e = [encode_fen(d[k]) for d in D]; return torch.tensor(np.stack([x[0] for x in e]).astype(np.int64)), torch.tensor([[int(x[1]), int(x[2])] for x in e])
BD = {k: enc(k) for k in KEY}; col = {k: torch.tensor([d[k] for d in D]) for k in ("M", "T", "R")}
def go(k, patch=None, keep=False):
    b, a = BD[k]; o = []
    with torch.no_grad():
        for i in range(0, N, 100): o.append(hk.run(b[i:i+100], a[i:i+100], keep=("resid",) if keep else (), resid_patch=patch(slice(i, i+100)) if patch else None))
    P = torch.cat([x.pol for x in o]); base = torch.stack([P[i, r].mean() for i, r in enumerate(ref)])
    return {m: (P[ar, col[m]] - base).double().numpy() for m in "MT"}, [torch.cat([x.resid[(l, "post")] for x in o]) for l in range(L)] if keep else None
O, R0 = go("fen", keep=True); R, _ = go("rescue"); C, _ = go("control")
def bs(f, n, k=4000): return [round(float(v), 3) for v in np.percentile([f(rng.integers(0, n, n)) for _ in range(k)], [2.5, 97.5])]
def rep(m, t):
    n = len(m); f = lambda g: [round(float(g(np.arange(n))), 3), bs(g, n)]; d = m - t
    return {"n": n, "M": f(lambda j: m[j].mean()), "T": f(lambda j: t[j].mean()), "M - T": f(lambda j: d[j].mean()), "median M - T": f(lambda j: np.median(d[j])), "leak": f(lambda j: t[j].mean() / m[j].mean()), "M rises more than T": f(lambda j: (d[j] > 0).mean())}
em, et = R["M"] - C["M"], R["T"] - C["T"]; st = np.array([d["threat"][0] != "in check" and d["threat"][1] < .05 for d in D]); how = np.array([d["how"] for d in D])
res = {"model": src, "all": rep(em, et), "strict": rep(em[st], et[st]), **{h: rep(em[how == h], et[how == h]) for h in ("guard", "block") if (how == h).sum() > 15}}
res["M preferred to T: original / rescue / control"] = [round(float((A["M"] > A["T"]).mean()), 3) for A in (O, R, C)]
res["engine: M better than T: original / rescue / control"] = [round(float(np.mean([d["wM"][k] > d["wT"][k] for d in D])), 3) for k in range(3)]
rt = col["R"] % 64; res["route: drop when R's to-square is restored after layer"] = {}
for l in ((4, 6, 8) if L == 13 else (4, 6, 8, 9)):
    def patch(s, l=l):
        def fn(x): x = x.clone(); q = torch.arange(len(x)); x[q, rt[s]] = R0[l][s][q, rt[s]]; return x
        return {(l, "post"): fn}
    P, _ = go("rescue", patch); res["route: drop when R's to-square is restored after layer"][l + 1] = {k: v for k, v in rep(R["M"] - P["M"], R["T"] - P["T"]).items() if k in ("M", "T", "M - T")}
json.dump(res, open(out + ".json", "w"), indent=1)
for k, v in res.items():
    if isinstance(v, dict): print(k); [print("   ", a, b) for a, b in v.items()]
    else: print(k, v)
