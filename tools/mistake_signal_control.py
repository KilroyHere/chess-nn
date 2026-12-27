"""Control for tools/mistake_signal.py (val): is the extra signal about THIS network or just a richer view of the board?
Adds, to the same outputs-only features, 60 principal components of: the raw board (64 x 13 one-hot + played move's
squares), the 1M model's residual, or the 9M's residual, at the 9M's played move. Repeated 5-fold CV (3 seeds).

    PYTHONPATH=. python tools/mistake_signal_control.py experiments/interp/mistake_signal_control_val.json
"""
import csv, json, sys, warnings
import chess, numpy as np, torch
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings("ignore")
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from pt.engine import legal_moves
from tools.hooked import Hooked, Val

def fit(a):
    base, extra, y, seed = a
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(base, y):
        X = [base]
        for E in extra:
            sc = StandardScaler().fit(E[tr]); X.append(PCA(60, random_state=0, svd_solver="randomized").fit(sc.transform(E[tr])).transform(sc.transform(E)))
        X = np.hstack(X); m = make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=1000)).fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
    return p

if __name__ == "__main__":
    torch.set_num_threads(4); rng = np.random.default_rng(0); val = Val()
    r = list(csv.DictReader(open("experiments/interp/mistakes_n9_val.csv")))
    pos = [x for x in r if x["class"] == "mistake"]; neg = [x for x in r if x["class"] != "mistake"]
    rows = pos + [neg[i] for i in rng.choice(len(neg), 2500, replace=False)]; y = np.array([1]*len(pos) + [0]*2500)
    ids = [int(x["val_row"]) for x in rows]; b, a = val.tensors(ids)
    mv = [chess.Move.from_uci(x["model_move"]) for x in rows]; f = torch.tensor([m.from_square for m in mv]); t = torch.tensor([m.to_square for m in mv])
    def resid(path, layers):
        hk = Hooked(path); O, R = [], []
        with torch.no_grad():
            for i in range(0, len(b), 100):
                o = hk.run(b[i:i+100], a[i:i+100], keep=("resid",)); ar = torch.arange(len(o.pol))
                R.append(torch.cat([torch.cat([x[ar, t[i:i+100]], x[ar, f[i:i+100]], x.mean(1)], 1) for x in (hk.m.norm(o.resid[(l, "post")]) for l in layers)], 1))
                for k in range(len(o.pol)):
                    lp = torch.log_softmax(o.pol[k, val.legal(ids[i+k])], 0); s = torch.cat([lp.topk(min(3, len(lp))).values, torch.full((3,), -20.)])[:3]
                    O.append(s.tolist() + [float(s[0]-s[1]), float(-(lp.exp()*lp).sum()), float(o.val[k]), abs(float(o.val[k])), len(lp)])
        return np.array(O), torch.cat(R).numpy().astype(float)
    O9, R9 = resid("weights/n9_full_ema", (5, 9, 12)); O1, R1 = resid("weights/l1long_d14_ema", (5, 9, 13))
    oh = lambda x, n: torch.nn.functional.one_hot(x, n).double()
    raw = torch.cat([oh(b, 13).reshape(len(b), -1), oh(f, 64), oh(t, 64), oh(b[torch.arange(len(b)), f], 13), oh(b[torch.arange(len(b)), t], 13)], 1).numpy()
    base = np.hstack([O9, np.stack([np.bincount(x, minlength=13) for x in b.numpy()])]); both = np.hstack([base, O1])
    S = {"9M outputs": (base, []), "+ raw board": (base, [raw]), "+ 1M outputs": (both, []), "+ 1M residual and outputs": (both, [R1]), "+ 9M residual": (base, [R9]), "+ 1M residual, outputs and 9M residual": (both, [R1, R9])}
    torch.set_num_threads(1)
    with ProcessPoolExecutor(4) as ex: P = list(ex.map(fit, [(B, E, y, s) for B, E in S.values() for s in range(3)]))
    M = {k: np.mean(P[3*i:3*i+3], 0) for i, k in enumerate(S)}; idx = [rng.integers(0, len(y), len(y)) for _ in range(500)]
    auc = lambda p, i=slice(None): roc_auc_score(y[i], p[i]); res = {k: {"auc": round(auc(p), 3), "ci": np.percentile([auc(p, i) for i in idx], [2.5, 97.5]).round(3).tolist()} for k, p in M.items()}
    for x, z in (("+ 9M residual", "+ 1M residual and outputs"), ("+ 1M residual, outputs and 9M residual", "+ 1M residual and outputs"), ("+ 9M residual", "+ raw board")):
        d = [auc(M[x], i) - auc(M[z], i) for i in idx]; res[f"[{x}] minus [{z}]"] = {"diff": round(auc(M[x]) - auc(M[z]), 3), "ci": np.percentile(d, [2.5, 97.5]).round(3).tolist()}
    json.dump(res, open(sys.argv[1], "w"), indent=1); print(json.dumps(res, indent=1))
