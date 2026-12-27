"""A16, follow-ups after the main result: (a) do the movers look at R-to only from the punished move's square? (b) what stands on R-to when they matter? CPU, ~1 min.

    PYTHONPATH=. python tools/reply_circuit_split.py weights/n9_full_ema experiments/interp/reply_circuit_n9 [threads]
"""
import sys
code = open("tools/reply_circuit.py").read(); exec(code[code.index("import json"):code.index("name = lambda")])
src, out = sys.argv[1:3]; order = [tuple(x) for x in json.load(open(out + ".json"))["order"]["movers"]]; res = {}
# (a) fresh cases: attention to R-to from M-to, from the twin's square, and from other squares a legal move of ours could go to
T = torch.tensor([d["T"] % 64 for d in F.D]); ot = torch.zeros(F.n, 64)
for i, d in enumerate(F.D):
    for m in chess.Board(d["fen"]).legal_moves:
        if m.to_square not in (d["M"] % 64, d["T"] % 64, d["R"] % 64) and m.from_square != d["M"] // 64: ot[i, m.to_square] = 1
ot /= ot.sum(1, keepdim=True).clamp_min(1); at = {}
for k in "or":
    o = [hk.run(F.b[k][0][i:i+140], F.b[k][1][i:i+140], keep=("attn",)) for i in range(0, F.n, 140)]; at[k] = {(l, h): torch.cat([x.attn[l] for x in o])[F.ar, h, :, F.Rt] for l, h, q in order[:12] if q == "Mt"}
def bs(v): v = np.asarray(v, float); return [round(float(v.mean()), 3), *np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(1000)], [2.5, 97.5]).round(3).tolist()]
res["attention to R-to in the fresh cases, reply works / off"] = {f"L{l+1}.{h+1}": {n: [round(float(f(at[k][l, h]).mean()), 3) for k in "or"] for n, f in (("from M's square", lambda a: a[F.ar, F.Mt]), ("from the twin's square", lambda a: a[F.ar, T]), ("from other landing squares", lambda a: (a * ot).sum(1)))} | {"M - twin, reply works": bs((at["o"][l, h][F.ar, F.Mt] - at["o"][l, h][F.ar, T]).numpy())} for l, h in at["o"]}
# (b) held-out half and fresh: share of all edges carried by L13.5 and by the other movers, by what stands on R-to
full = {}
for n, s in (("held out", B), ("fresh", F)):
    E = s.edges(); ed = lambda cs: s.v["r"] - s.go(heads=[(l, h, q, E[q][l][:, h]) for l, h, q in cs]); al = ed([(l, h, q) for l in range(L) for h in range(H) for q in ("Mt", "Mf")]); top = [c for c in order[:12] if c[:2] == order[0][:2]]; q13, rest = ed(top), ed([c for c in order[:12] if c not in top])
    x = s.b["r"][0][s.ar, s.Rt].numpy(); G = {"our queen": x == 5, "our king's area or king check": np.zeros(s.n, bool), "our other piece": (x > 0) & (x < 5), "empty": x == 0}
    for i, d in enumerate(s.D):
        b = chess.Board(d["fen"]); b.push(chess.Move(d["M"] // 64, d["M"] % 64)); r = chess.Move(d["R"] // 64, d["R"] % 64)
        if b.piece_type_at(r.from_square) == 1 and r.to_square < 8: r.promotion = 5
        G["our king's area or king check"][i] = b.gives_check(r)
    G["empty"] &= ~G["our king's area or king check"]; G["our other piece"] &= ~G["our king's area or king check"]; G["our queen"] &= ~G["our king's area or king check"]; G = {("reply gives check" if "check" in k else k): v for k, v in G.items()}
    full[n] = {k: {"n": int(g.sum()), "edge effect, logits": bs(al[g]), "share by " + name13: ci(q13[g], al[g]), "share by the other movers in the top 12": ci(rest[g], al[g])} for name13 in [f"L{order[0][0]+1}.{order[0][1]+1}"] for k, g in G.items() if g.sum() > 14}
res["by what stands on R-to"] = full; json.dump(res, open(out + "_split.json", "w"), indent=1)
for k, v in res.items(): print(k); [print("  ", a, json.dumps(b)) for a, b in v.items()]
