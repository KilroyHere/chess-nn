"""Summary numbers for question A (experiments/trees): python tools/tree_summary.py census.json [census2.json ...]"""
import collections, json, sys
import numpy as np
for p in sys.argv[1:]:
    d = json.load(open(p)); R = [r for r in d["features"] if "tree 8" in r]; names = d["names"]; g = lambda k, m, R=R: np.array([r[k][m] for r in R if k in r]); md = lambda x: round(float(np.nanmedian(x)), 3) if len(x) else None
    print(f"\n== {p}: {len(R)} scored, {len(d['features']) - len(R)} skipped; median density {md([r['density'] for r in R])}")
    for k in ("tree 2", "tree 4", "tree 8", "tree 16", "tree 32", "linear", "boosted", "tree 8, piece facts only", "tree 8, boards shuffled"):
        x = g(k, "R2"); print(f"{k:28s} n {len(x)} median R2 {md(x)}  share >=.5 {np.mean(x >= .5):.3f}  >=.7 {np.mean(x >= .7):.3f}", "median edit R2", md(g(k, "edit R2")) if "edit R2" in R[0].get(k, {}) else "")
    B = [r for r in R if "boosted" in r]; print("same features as boosted:", {k: md(g(k, "R2", B)) for k in ("tree 8", "tree 32", "linear", "boosted")})
    P = [r for r in R if r["tree 8"]["R2"] >= .5]; print(f"passing (8 leaves, R2 >= .5): {len(P)} = {len(P) / len(R):.1%}; edit R2 median {md(g('tree 8', 'edit R2', P))}, boosted on them {md(g('boosted', 'edit R2', P))}; R2 lost with piece facts only: median {md([r['tree 8']['R2'] - r['tree 8, piece facts only']['R2'] for r in P])}; share losing >= .2 {np.mean([r['tree 8']['R2'] - r['tree 8, piece facts only']['R2'] >= .2 for r in P]):.2f}")
    if P: print("stability medians", {k: md([r["stability"][k] for r in P]) for k in P[0]["stability"]}, "| root back in >= 80% of refits for", round(float(np.mean([r["stability"]["same root fact"] >= .8 for r in P])), 2))
    print("root facts of the passing ones:", collections.Counter(names[r["splits"][0]] for r in P).most_common(25))
