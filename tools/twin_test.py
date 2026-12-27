"""A15: is the reply's effect specific to the move that allows it? (CPU, ~20 s)

    PYTHONPATH=. python tools/twin_test.py weights/n9_full_ema experiments/interp/twin_test_n9 [threads]
"""
import json, sys
import chess, numpy as np, torch
from pawn.board import encode_fen
from tools.hooked import Hooked
torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 4); src, out = sys.argv[1:3]; hk = Hooked(src); L = hk.L; rng = np.random.default_rng(0)
D = [d for d in map(json.loads, open("experiments/interp/reply_edits.jsonl")) if d["class"] == "reply"]; T = [json.loads(x) for x in open("experiments/interp/reply_twins.jsonl")]
assert [d["row"] for d in D] == [t["row"] for t in T]
K = [i for i, t in enumerate(T) if t["same"] or t["other"]]; D, T = [D[i] for i in K], [T[i] for i in K]; N = len(D)
def enc(k):
    e = [encode_fen(d[k]) for d in D]; return torch.tensor(np.stack([x[0] for x in e]).astype(np.int64)), torch.tensor([[int(x[1]), int(x[2])] for x in e])
BD = {k: enc(k) for k in ("fen", "rescue", "control")}; ref = []
for d, t in zip(D, T):
    s = set.intersection(*[{m.from_square * 64 + m.to_square for m in chess.Board(d[k]).legal_moves} for k in BD]) - {d["M"], d["B"]} - {x["m"] for x in t["same"] + t["other"]}; ref.append(sorted(s))
tw = lambda f: [[x["m"] for x in f(t)] for t in T]
G = {"M": [[d["M"]] for d in D], "same piece": tw(lambda t: t["same"]), "same piece, geometric": tw(lambda t: [x for x in t["same"] if x["geometric"]]), "same piece, deeper": tw(lambda t: [x for x in t["same"] if not x["geometric"]]), "other piece": tw(lambda t: t["other"])}
def val(P): return {k: np.array([float(P[i, m].mean() - P[i, ref[i]].mean()) if m and ref[i] else np.nan for i, m in enumerate(v)]) for k, v in G.items()}
def go(k, patch=None, keep=False):
    b, a = BD[k]; o = []
    with torch.no_grad():
        for i in range(0, N, 100): o.append(hk.run(b[i:i+100], a[i:i+100], keep=("resid",) if keep else (), resid_patch=patch(slice(i, i+100)) if patch else None))
    return val(torch.cat([x.pol for x in o])), [torch.cat([x.resid[(l, "post")] for x in o]) for l in range(L)] if keep else None
O, R0 = go("fen", keep=True); R, _ = go("rescue"); C, _ = go("control"); E = {k: R[k] - C[k] for k in G}
strict = np.array([t["threat"][0] != "in check" and t["threat"][1] < .05 for t in T])
def bs(f, n, k=2000): return np.percentile([f(rng.integers(0, n, n)) for _ in range(k)], [2.5, 97.5]).round(3).tolist()
def comp(k, m, A=E):
    i = np.where(m & np.isfinite(A[k]) & np.isfinite(A["M"]))[0]; a, b = A["M"][i], A[k][i]; n = len(i)
    if n < 12: return {"n": n}
    return {"n": n, "effect on M": [round(a.mean(), 3), bs(lambda j: a[j].mean(), n)], "effect on twin": [round(b.mean(), 3), bs(lambda j: b[j].mean(), n)], "M - twin": [round((a - b).mean(), 3), bs(lambda j: (a - b)[j].mean(), n)],
            "leak": [round(b.mean() / a.mean(), 3), bs(lambda j: b[j].mean() / a[j].mean(), n)], "M moves more than twin": [round(float((a > b).mean()), 3), bs(lambda j: (a > b)[j].mean(), n)]}
al = np.ones(N, bool); res = {"model": src, "rescue - control": {k: comp(k, al) for k in G if k != "M"}, "strict (R harmless if M is skipped)": {k: comp(k, strict) for k in G if k != "M"}}
# does the network already prefer the twin to M on the original board, and does the gap close when R is switched off?
g = lambda A, k: (A[k] - A["M"])[np.isfinite(A[k]) & np.isfinite(A["M"])]
res["twin above M: original / rescue / control"] = {k: [round(float((g(A, k) > 0).mean()), 3) for A in (O, R, C)] for k in ("same piece", "same piece, geometric", "same piece, deeper")}
rt = torch.tensor([d["R"] % 64 for d in D]); route = {}
for l in ((2, 4, 6, 8) if L == 13 else (2, 4, 6, 8, 9)):
    def patch(s, l=l):
        def fn(x): x = x.clone(); q = torch.arange(len(x)); x[q, rt[s]] = R0[l][s][q, rt[s]]; return x
        return {(l, "post"): fn}
    P, _ = go("rescue", patch); dr = {k: R[k] - P[k] for k in G}; route[f"after layer {l+1}"] = {k: {a: v for a, v in comp(k, al, dr).items() if a != "M moves more than twin"} for k in ("same piece", "same piece, deeper")}
res["route: drop when R's to-square is restored"] = route; json.dump(res, open(out + ".json", "w"), indent=1)
for k, v in res.items():
    print(k, v if not isinstance(v, dict) else ""); 
    if isinstance(v, dict): [print("   ", a, b) for a, b in v.items()]
