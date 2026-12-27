"""A18, after the main result: pooled strength ratio, and how A16's movers and the quiet-chosen ones look at R-to. CPU, seconds.

    PYTHONPATH=. python tools/quiet_desc.py weights/n9_full_ema experiments/interp/quiet_test_n9 [threads]
"""
import re, sys
code = open("tools/quiet_test.py").read(); argv = sys.argv[:];
c0 = open("tools/reply_circuit.py").read(); sys.argv = [argv[0], argv[1], argv[2], argv[3] if len(argv) > 3 else "4"]; exec(c0[c0.index("import json"):c0.index("D = [d for d in map")]); src, out = argv[1:3]
D = [json.loads(x) for x in open("experiments/interp/quiet_edits.jsonl")]; S = {(k, sp): Set([d for d in D if d["kind"] == k and d["split"] == sp]) for k in ("quiet", "forcing") for sp in ("find", "test")}; exec(code[code.index("def bs(v)"):code.index("# 1. strength")]); exec(code[code.index("def ratio("):].split("\n")[0])
W = {k: [np.concatenate(z) for z in zip(*[(S[k, sp].v["r"] - polc(S[k, sp]), np.array([x["wp"][1] - x["wp"][2] for x in S[k, sp].D])) for sp in ("find", "test")])] for k in ("quiet", "forcing")}
main = json.load(open(out + ".json"))["3 circuit"]["movers"]; res = {"quiet / forcing, all cases pooled (not the planned test)": ratio(W["quiet"], W["forcing"]), "attention to R-to from M's landing square, test cases: reply works / off": {}}
A = {}
for k in ("quiet", "forcing"):
    s = S[k, "test"]
    for w in "or":
        o = [hk.run(s.b[w][0][i:i+140], s.b[w][1][i:i+140], keep=("attn",)) for i in range(0, s.n, 140)]; A[k, w] = [torch.cat([x.attn[l] for x in o])[s.ar, :, s.Mt, s.Rt] for l in range(L)]
for t, hs in (("A16's set", main["A16's set"]), ("quiet-chosen", list(main["chosen on quiet find cases"]))):
    for x in hs:
        if not x.endswith("Mt"): continue
        l, h = map(int, re.match(r"L(\d+)\.(\d+)", x).groups()); res["attention to R-to from M's landing square, test cases: reply works / off"].setdefault(t, {})[x] = {k: [round(float(A[k, w][l - 1][:, h - 1].mean()), 3) for w in "or"] for k in ("quiet", "forcing")}
json.dump(res, open(out + "_desc.json", "w"), indent=1); print(src); [print(" ", k, json.dumps(v)) for k, v in res.items()]
