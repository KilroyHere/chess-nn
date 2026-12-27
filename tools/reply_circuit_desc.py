"""A16, descriptive: what the writer and mover heads look at, and why (held-out half and fresh cases pooled). CPU, seconds.

    PYTHONPATH=. python tools/reply_circuit_desc.py weights/n9_full_ema experiments/interp/reply_circuit_n9 [threads]
"""
import sys
code = open("tools/reply_circuit.py").read(); exec(code[code.index("import json"):code.index("class Set:")])
src, out = sys.argv[1:3]; order = json.load(open(out + ".json"))["order"]; REL = ["file/rank", "diagonal", "knight", "king", "pawn up", "pawn down", "open orthogonal", "open diagonal", "attacks", "pin"]
D = [d for d in map(json.loads, open("experiments/interp/reply_edits.jsonl")) if d["class"] == "reply"]; p = rng.permutation(len(D)); D = [D[i] for i in sorted(p[280:])] + [json.loads(x) for x in open("experiments/interp/deeper_twins.jsonl")]
def diff(d):
    a, b = chess.Board(d["fen"]).piece_map(), chess.Board(d["rescue"]).piece_map(); return [q for q in a if q not in b][0], [q for q in b if q not in a][0]
n = len(D); ar = torch.arange(n); Q = {"R-to": [d["R"] % 64 for d in D], "R-from": [d["R"] // 64 for d in D], "M-to": [d["M"] % 64 for d in D], "M-from": [d["M"] // 64 for d in D], "X before": [diff(d)[0] for d in D], "X after": [diff(d)[1] for d in D]}; Q = {k: torch.tensor(v) for k, v in Q.items()}
P = {}
for k in ("fen", "rescue"):
    e = [encode_fen(d[k]) for d in D]; b, a = torch.tensor(np.stack([x[0] for x in e]).astype(np.int64)), torch.tensor([[int(x[1]), int(x[2])] for x in e]); rel = relations(b, hk.geom).float(); o = [hk.run(b[i:i+100], a[i:i+100], keep=("attn", "parts")) for i in range(0, n, 100)]
    P[k] = (b, rel, [torch.cat([x.attn[l] for x in o]) for l in range(L)], [{z: torch.cat([x.parts[l][z].expand(len(x.pol), H, 64, 64) for x in o]) for z in ("content", "pos", "rel")} for l in range(L)])
m = lambda x: round(float(x.float().mean()), 3); res = {"cases": n, "writers": {}, "movers": {}}
for l, h in [c for c in order["writers"][:12] if c[1] >= 0]:
    r = {}
    for k, t in (("reply works", "fen"), ("reply off", "rescue")): w = P[t][2][l][ar, h, Q["R-to"]]; r[k] = {z: m(w[ar, s]) for z, s in Q.items()}; b = P[t][0]; r[k]["our pieces"] = m((w * ((b > 0) & (b < 7))).sum(1)); r[k]["their pieces"] = m((w * (b > 6)).sum(1)); r[k]["empty"] = m((w * (b == 0)).sum(1))
    w, rl = P["fen"][2][l][ar, h, Q["R-to"]], P["fen"][1]; r["attention along told relations (share of attention, share of squares)"] = {REL[j]: [m((w * x[ar, Q["R-to"]]).sum(1)), m(x[ar, Q["R-to"]].mean(1))] for d_, y in (("", rl),) for j in range(min(10, y.shape[1])) for x in (torch.maximum(y[:, j], y[:, j].transpose(1, 2)),)}
    res["writers"][f"L{l+1}.{h+1}"] = r
for l, h, q in order["movers"][:8]:
    s = Q["M-to" if q == "Mt" else "M-from"]; w = P["fen"][2][l][ar, h, s]; at = w[ar, Q["R-to"]]; rl = P["fen"][1]; r = {"attention to R-to: reply works / off": [m(at), m(P["rescue"][2][l][ar, h, s, Q["R-to"]])], "rank of R-to among 64 squares (median)": int((w > at[:, None]).sum(1).median()) + 1}
    r["why: score parts at R-to minus the average square"] = {z: m(x[l][z][ar, h, s, Q["R-to"]] - x[l][z][ar, h, s].mean(1)) for z in ("content", "pos", "rel") for x in (P["fen"][3],)}
    r["attention to R-to by relation between the two squares (n)"] = {}
    for j in range(min(10, rl.shape[1])):
        z = torch.maximum(rl[ar, j, s, Q["R-to"]], rl[ar, j, Q["R-to"], s]) > 0
        if z.sum() > 9: r["attention to R-to by relation between the two squares (n)"][REL[j]] = [m(at[z]), int(z.sum())]
    z = rl[ar, :, s, Q["R-to"]].sum(1) + rl[ar, :, Q["R-to"], s].sum(1) == 0; r["attention to R-to by relation between the two squares (n)"]["no relation"] = [m(at[z]), int(z.sum())]; res["movers"][f"L{l+1}.{h+1} at {q}"] = r
json.dump(res, open(out + "_desc.json", "w"), indent=1)
for g in ("writers", "movers"): print(g); [print(" ", k, json.dumps(v)) for k, v in res[g].items()]
