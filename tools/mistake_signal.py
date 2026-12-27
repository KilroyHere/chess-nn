"""Gate for Phase B: do activations predict the network's own mistakes beyond what its outputs already show? (CPU, ~1 min)

    PYTHONPATH=. python tools/mistake_signal.py val|puzzles <lens cache dir> <out.json>

Positions: val = all 282 mistakes (A3) + 2,500 other 'test' rows; puzzles = all 927 failures + 2,000 successes.
5-fold cross-validated L2 logistic regression, AUC for "the played move is a mistake", 95% bootstrap interval; the
difference to the outputs-only model is bootstrapped on the same positions. Inputs:
  board     piece counts, number of legal moves, in check, played move is capture / check / leaves the piece en prise
  outputs   board + policy top-3 log-probs, margin, entropy, value
  lens      outputs + tuned-lens log-prob and top-1 flag of the played move at every layer
  resid     outputs + residual at the played move's to- and from-square and the board mean, layers 6, 10, 13 (PCA, 60 dims)
"""
import csv, json, sys
import chess, numpy as np, torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from pawn.board import encode_fen
from pt.engine import legal_moves
from tools.hooked import Hooked
torch.set_num_threads(2)
kind, cache, out = sys.argv[1:4]
rng = np.random.default_rng(0); hk = Hooked("weights/n9_full_ema"); L = hk.L
LENS = []
for sd in torch.load(f"{cache}/tuned_lens.pt"):
    A = torch.nn.Linear(hk.D, hk.D); A.load_state_dict(sd); LENS.append(A)
if kind == "val":
    r = list(csv.DictReader(open("experiments/interp/mistakes_n9_val.csv"))); F_, bad, n = "fen_side_to_move_as_white", (lambda x: x["class"] == "mistake"), 2500
else:
    r = list(csv.DictReader(open("experiments/interp/mistakes_n9_puzzles.csv"))); F_, bad, n = "fen", (lambda x: x["first_move_ok"] == "0"), 2000
pos = [x for x in r if bad(x)]; neg = [x for x in r if not bad(x)]
rows = pos + [neg[i] for i in rng.choice(len(neg), n, replace=False)]; y = np.array([1]*len(pos) + [0]*n)
PV = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 100}
def hangs(bd, m):
    pc = bd.piece_type_at(m.from_square)
    if pc == 6: return False
    bd.push(m); atk = bd.attackers(bd.turn, m.to_square)
    h = bool(atk) and ((not bd.attackers(not bd.turn, m.to_square)) or min(PV[bd.piece_type_at(s)] for s in atk) < PV[m.promotion or pc])
    bd.pop(); return h
B_, O_, S_, R_ = [], [], [], []
bds = [chess.Board(x[F_]) for x in rows]; e = [encode_fen(b.fen()) for b in bds]
b = torch.tensor(np.stack([x[0] for x in e]).astype(np.int64)); a = torch.tensor([[int(x[1]), int(x[2])] for x in e])
with torch.no_grad():
    for i in range(0, len(b), 100):
        o = hk.run(b[i:i+100], a[i:i+100], keep=("resid",))
        ps = [hk.policy_from(LENS[l](o.resid[(l, "post")])) for l in range(L-1)]
        for k in range(len(o.pol)):
            bd = bds[i+k]; lm = legal_moves(bd, e[i+k][3]); lg = [q for q, _ in lm]
            lp = torch.log_softmax(o.pol[k, lg], 0); j = int(lp.argmax()); mv = lm[j][1]
            t = torch.cat([lp.topk(min(3, len(lp))).values, torch.full((3,), -20.)])[:3]
            B_.append(np.bincount(e[i+k][0], minlength=13).tolist() + [len(lg), bd.is_check(), bd.is_capture(mv), bd.gives_check(mv), hangs(bd, mv)])
            O_.append(t.tolist() + [float(t[0]-t[1]), float(-(lp.exp()*lp).sum()), float(o.val[k]), abs(float(o.val[k]))])
            ll = [torch.log_softmax(p[k, lg], 0) for p in ps]
            S_.append([float(q[j]) for q in ll] + [float(q.argmax() == j) for q in ll])
            R_.append(torch.cat([torch.cat([hk.m.norm(o.resid[(l, "post")][k])[lg[j] % 64], hk.m.norm(o.resid[(l, "post")][k])[lg[j] // 64], hk.m.norm(o.resid[(l, "post")][k]).mean(0)]) for l in (5, 9, 12)]).numpy())
B_, O_, S_, R_ = (np.array(x, float) for x in (B_, O_, S_, R_))
def cv(parts, C, pca=None):
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(B_, y):
        X = np.hstack(parts)
        if pca is not None:
            sc = StandardScaler().fit(pca[tr]); pc = PCA(60, random_state=0).fit(sc.transform(pca[tr])); X = np.hstack([X, pc.transform(sc.transform(pca))])
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000)).fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
    return p
P = {"board": cv([B_], .1), "outputs": cv([B_, O_], .1), "lens": cv([B_, O_, S_], .1), "resid": cv([B_, O_], .01, R_), "lens + resid": cv([B_, O_, S_], .01, R_)}
idx = [rng.integers(0, len(y), len(y)) for _ in range(500)]
res = {"set": kind, "mistakes": len(pos), "others": n}
for k, p in P.items():
    d = [roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], P["outputs"][i]) for i in idx]; s = [roc_auc_score(y[i], p[i]) for i in idx]
    res[k] = {"auc": round(roc_auc_score(y, p), 3), "ci": np.percentile(s, [2.5, 97.5]).round(3).tolist(), "minus outputs": round(roc_auc_score(y, p) - roc_auc_score(y, P["outputs"]), 3), "diff ci": np.percentile(d, [2.5, 97.5]).round(3).tolist()}
json.dump(res, open(out, "w"), indent=1); print(json.dumps(res))
