"""A15b, post hoc: is the effect only there when the reply piece attacks M's landing square but not T's?

    PYTHONPATH=. python tools/deeper_split.py weights/n9_full_ema experiments/interp/deeper_split_n9 [threads]
"""
import json, re, sys
src_ = open("tools/deeper_test.py").read(); exec(src_[src_.index("import json"):src_.index("def bs(")])
em, et = R["M"] - C["M"], R["T"] - C["T"]
def hits(d, k):
    b = chess.Board(d["fen"]); b.push(chess.Move(d[k] // 64, d[k] % 64)); r = chess.Move(d["R"] // 64, d["R"] % 64)
    if b.piece_type_at(r.from_square) == 1 and r.to_square < 8: r.promotion = 5
    b.push(r); return (d[k] % 64) in b.attacks(r.to_square), b.is_check(), b.is_capture(r)
hm, ht = [np.array([hits(d, k)[0] for d in D]) for k in "MT"]; chk = np.array([hits(d, "M")[1] for d in D]); cap = np.array([chess.Board(d["fen"]).piece_at(d["R"] % 64) is not None for d in D])
def rep(m):
    d = (em - et)[m]; n = len(d); b = [d[rng.integers(0, n, n)].mean() for _ in range(4000)]
    return {"n": n, "M - T": round(float(d.mean()), 3), "ci": [round(float(v), 3) for v in np.percentile(b, [2.5, 97.5])], "median": round(float(np.median(d)), 3), "M rises more": round(float((d > 0).mean()), 3)}
res = {"reply then attacks M's landing square, not T's": rep(hm & ~ht), "all other cases": rep(~(hm & ~ht)), "reply checks": rep(chk), "reply captures": rep(cap & ~chk), "quiet reply": rep(~cap & ~chk)}
json.dump(res, open(out + ".json", "w"), indent=1); print(src); [print("  ", k, v) for k, v in res.items()]
