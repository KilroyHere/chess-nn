"""Exploratory, after the census: does an 8-leaf tree need relational facts (attacks, reach, exchanges, pins, checks, king distance), or only what stands where?

    PYTHONPATH=. OMP_NUM_THREADS=1 python tools/tree_relational.py DATA.npz CENSUS.json OUT.json
"""
import json, sys
import numpy as np
from joblib import Parallel, delayed
import tools.tree_features as T
T.load(sys.argv[1]); names = T.G["names"]
STATIC = [j for j, n in enumerate(names) if j < 15 or n in ("rank (1 = our side)", "file (a = 1)", "distance from centre", "distance from the edge files", "light square", "value of the piece here", "material: ours minus theirs", "total material", "number of pieces", "we can castle", "they can castle")]
def f_(r):
    f = r["feature"]; y, yt = T.act("dev", f), T.act("test", f); ix, w = T.sample(y, np.random.default_rng(f)); t = T.cart(8).fit(T.G["X_dev"][ix][:, STATIC], y[ix], w); return r["tree 8"]["R2"], T.r2(yt, t.predict(T.G["X_test"][:, STATIC]))
R = [r for r in json.load(open(sys.argv[2]))["features"] if "tree 8" in r]; A = np.array(Parallel(4, backend="threading")(delayed(f_)(r) for r in R)); p = A[:, 0] >= .5; g = A[:, 0] - A[:, 1] >= .2
out = {"static facts": [names[j] for j in STATIC], "features": len(R), "passing": int(p.sum()), "passing and losing >= 0.2 R2 without relational facts": int((p & g).sum()), "share of all scored features": round(float((p & g).mean()), 3), "share of passing": round(float(g[p].mean()), 3), "ids": [r["feature"] for r, k in zip(R, p & g) if k], "root facts": [names[r["splits"][0]] for r, k in zip(R, p & g) if k]}
json.dump(out, open(sys.argv[3], "w"), indent=1); print(json.dumps({k: v for k, v in out.items() if k not in ("ids", "static facts")}))
