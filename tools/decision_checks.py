"""Three checks on A3/A10 before building on them (CPU, ~10 min).

    PYTHONPATH=. python tools/decision_checks.py weights/n9_full_ema <cache dir of tools/mistakes.py> experiments/interp/decision_checks_n9

1. exploitable?  A re-ranker over the tuned-lens log-probabilities of every layer (a linear mix, and a small MLP per
                 move) fitted on 'dev' validation rows 2000-8000, on puzzle 'dev', or on both; scored on 'test'
                 rows and puzzle 'test' against the final layer alone. Puzzle score = first move matches the solution.
2. circular?     Share of dropped failures fixed by mean-ablating the last MLP, by the last layer that had the
                 solution on top. If only the ones lost at the very last layer are fixed, "the last MLP drops
                 it" mostly restates the selection.
3. safety prior? Over ALL puzzles (no selection on the outcome): how the last MLP (real minus mean-ablated)
                 changes logit(solution) - max logit(other legal move), for solutions that leave the moved
                 piece en prise and solutions that do not. And over all legal moves of 1,000 'test' rows: its
                 effect on en-prise moves against the others, raw and among moves of similar probability before
                 the last MLP.
"""
import csv, json, sys
import chess, numpy as np, torch, torch.nn.functional as F
from pawn.board import encode_fen, uci_to_idx
from pt.engine import legal_moves
from tools.hooked import Hooked, Val, board_of, splits
torch.set_num_threads(4); torch.manual_seed(0)
src, cache, out = sys.argv[1:4]
hk = Hooked(src); L = hk.L; val = Val(); sp = splits(len(val))
log = lambda *a: print(*a, flush=True)
LENS = []
for sd in torch.load(f"{cache}/tuned_lens.pt"):
    A = torch.nn.Linear(hk.D, hk.D); A.load_state_dict(sd); LENS.append(A.eval())
mm = torch.zeros(hk.D, dtype=torch.float64)
with torch.no_grad():
    for i in range(0, 1000, 100):
        mm += hk.run(*val.tensors(sp["dev"][i:i+100]), keep=("mlp_out",)).mlp_out[L-1].double().sum((0, 1))
mm = (mm / 64000).float()
PV = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 100}

def hangs(bd, m):
    pc = bd.piece_type_at(m.from_square)
    if pc == chess.KING: return False
    bd.push(m)
    atk = bd.attackers(bd.turn, m.to_square)
    h = False
    if atk:
        h = (not bd.attackers(not bd.turn, m.to_square)) or min(PV[bd.piece_type_at(s)] for s in atk) < PV[m.promotion or pc]
    bd.pop(); return h

def scores(b, a, lgs, ablate=False):
    """per position: (n_legal, L) tuned-lens log-probs, and with ablate the logits real / last MLP mean-ablated"""
    X, P0, P1 = [], [], []
    with torch.no_grad():
        for i in range(0, len(b), 100):
            o = hk.run(b[i:i+100], a[i:i+100], keep=("resid",))
            ps = [hk.policy_from(LENS[l](o.resid[(l, "post")])) if l < L-1 else o.pol for l in range(L)]
            p1 = hk.run(b[i:i+100], a[i:i+100], mlp_patch={L-1: mm}).pol if ablate else None
            for k in range(len(o.pol)):
                lg = lgs[i+k]
                X.append(torch.stack([torch.log_softmax(p[k, lg], 0) for p in ps], 1))
                if ablate: P0.append(o.pol[k, lg]); P1.append(p1[k, lg])
    return X, P0, P1

def val_set(rows):
    b, a = val.tensors(rows); lgs = [torch.tensor(val.legal(i)) for i in rows]
    T = []
    for i, lg in zip(rows, lgs):
        p = torch.tensor(val.probs[i][:len(lg)]); T.append(p / p.sum())
    return b, a, lgs, T

cat = list(csv.DictReader(open("experiments/interp/mistakes_n9_puzzles.csv")))
def puz_set(rows):
    bds = [chess.Board(r["fen"]) for r in rows]; e = [encode_fen(x.fen()) for x in bds]
    b = torch.tensor(np.stack([x[0] for x in e]).astype(np.int64)); a = torch.tensor([[int(x[1]), int(x[2])] for x in e])
    lm = [legal_moves(bd, x[3]) for bd, x in zip(bds, e)]
    R = [[i for i, _ in l].index(uci_to_idx(r["solution_first_move"], x[3])) for l, r, x in zip(lm, rows, e)]
    return bds, b, a, [torch.tensor([i for i, _ in l]) for l in lm], lm, R

res = {"model": src}
vd = val_set(sp["dev"][2000:8000]); vt = val_set(sp["test"])
Xvd, _, _ = scores(*vd[:3]); Xvt, _, _ = scores(*vt[:3]); log("val done")
prow = {s: [r for r in cat if r["split"] == s] for s in ("dev", "test")}
pz = {s: puz_set(prow[s]) for s in prow}; Xp, P0, P1 = {}, {}, {}
for s in pz: Xp[s], P0[s], P1[s] = scores(pz[s][1], pz[s][2], pz[s][3], ablate=True)
log("puzzles done")

def pad(Xs, Ts):
    n = max(len(x) for x in Xs); M = torch.zeros(len(Xs), n, dtype=torch.bool); X = torch.zeros(len(Xs), n, L); T = torch.zeros(len(Xs), n)
    for k, (x, t) in enumerate(zip(Xs, Ts)): X[k, :len(x)] = x; T[k, :len(x)] = t; M[k, :len(x)] = True
    return X.clamp_min(-30), T, M
onehot = lambda Xs, R: [F.one_hot(torch.tensor(r), len(x)).float() for x, r in zip(Xs, R)]
Dv, Dp = pad(Xvd, vd[3]), pad(Xp["dev"], onehot(Xp["dev"], pz["dev"][5]))
Tv, Tp = pad(Xvt, vt[3]), pad(Xp["test"], onehot(Xp["test"], pz["test"][5]))
def acc(f, D):
    X, T, M = D
    with torch.no_grad(): s = f(X).masked_fill(~M, -1e9)
    return s.argmax(1) == T.argmax(1)
base = lambda X: X[..., -1]
bv, bp = acc(base, Tv), acc(base, Tp)
res["1 final layer alone"] = {"val agreement": float(bv.float().mean()), "puzzle first move": float(bp.float().mean())}
res["1 oracle: right move top-1 at ANY layer"] = {"val": float(((Tv[0].masked_fill(~Tv[2][..., None], -1e9).argmax(1) == Tv[1].argmax(1)[:, None]).any(1)).float().mean()),
    "puzzles": float(((Tp[0].masked_fill(~Tp[2][..., None], -1e9).argmax(1) == Tp[1].argmax(1)[:, None]).any(1)).float().mean())}
class Mix(torch.nn.Module):
    def __init__(s, deep):
        super().__init__(); s.w = torch.nn.Parameter(torch.zeros(L)); s.w.data[-1] = 1.
        s.net = torch.nn.Sequential(torch.nn.Linear(L, 64), torch.nn.GELU(), torch.nn.Linear(64, 1)) if deep else None
        if deep: torch.nn.init.zeros_(s.net[2].weight); torch.nn.init.zeros_(s.net[2].bias)
    def forward(s, X): return X @ s.w + (s.net(X / 5)[..., 0] if s.net else 0)
for tr, sets in (("val dev", [Dv]), ("puzzle dev", [Dp]), ("both", [Dv, Dp])):
    for deep in (False, True):
        torch.manual_seed(0); f = Mix(deep); opt = torch.optim.AdamW(f.parameters(), lr=3e-3, weight_decay=1e-3)
        for st in range(1500):
            loss = 0
            for X, T, M in sets:
                bi = torch.randint(0, len(X), (256,)); lp = torch.log_softmax(f(X[bi]).masked_fill(~M[bi], -1e9), 1)
                loss = loss - (T[bi] * lp.masked_fill(~M[bi], 0)).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        av, ap = acc(f, Tv), acc(f, Tp)
        sd = lambda x, y: float((x.float() - y.float()).std() / len(x) ** .5)
        res[f"1 re-ranker fitted on {tr}, {'MLP' if deep else 'linear'}"] = {"val change": float(av.float().mean() - bv.float().mean()), "val se": sd(av, bv), "puzzle change": float(ap.float().mean() - bp.float().mean()), "puzzle se": sd(ap, bp)}
        log(tr, deep, res[f"1 re-ranker fitted on {tr}, {'MLP' if deep else 'linear'}"])

# 2 + 3
by, unsel = {}, {True: [], False: []}
for s in pz:
    for k, r in enumerate(prow[s]):
        bd, lm, R = pz[s][0][k], pz[s][4][k], pz[s][5][k]
        if len(lm) < 2: continue
        p0, p1 = P0[s][k], P1[s][k]; o = torch.arange(len(p0)) != R
        unsel[hangs(bd, lm[R][1])].append((float((p0[R] - p0[o].max()) - (p1[R] - p1[o].max())), int(p0.argmax()) == R, int(p1.argmax()) == R))
        if r["first_move_ok"] == "0" and r["tuned_lens_rank_of_solution_by_layer"]:
            rk = [int(x) for x in r["tuned_lens_rank_of_solution_by_layer"].split()][:-1]
            last = max([i + 1 for i, x in enumerate(rk) if x == 1], default=0); g = "never" if not last else ("last on top at L12 (lost at L13)" if last == 12 else ("L10-11" if last >= 10 else "L1-9"))
            by.setdefault(g, []).append(int(p1.argmax()) == R)
res["2 failures fixed by removing the last MLP, by where the solution was last on top"] = {k: {"n": len(v), "fixed": float(np.mean(v))} for k, v in by.items()}
res["3 all puzzles: last MLP's effect on the solution's margin"] = {("en prise" if h else "not en prise"): {"n": len(v), "mean margin change": float(np.mean([x[0] for x in v])), "se": float(np.std([x[0] for x in v]) / len(v) ** .5),
    "accuracy with the MLP": float(np.mean([x[1] for x in v])), "accuracy without": float(np.mean([x[2] for x in v]))} for h, v in unsel.items()}
rows = sp["test"][:1000]; b, a, lgs, T = val_set(rows); _, q0, q1 = scores(b, a, lgs, ablate=True); D = []
for k, i in enumerate(rows):
    bd = board_of(val.boards[i], val.aux[i]); d = (q0[k] - q0[k].mean()) - (q1[k] - q1[k].mean()); lp = torch.log_softmax(q1[k], 0)
    for j, m in enumerate(lgs[k].tolist()):
        mv = chess.Move(m // 64, m % 64)
        if bd.piece_type_at(mv.from_square) == 1 and mv.to_square >= 56: mv.promotion = 5
        D.append((hangs(bd, mv), float(d[j]), float(lp[j])))
D = np.array(D, float); r3 = {"raw": {"en prise": float(D[D[:, 0] == 1, 1].mean()), "other": float(D[D[:, 0] == 0, 1].mean())}}
for lo, hi in ((-1, 0), (-2.5, -1), (-5, -2.5), (-9, -5)):
    s_ = D[(D[:, 2] > lo) & (D[:, 2] <= hi)]; h, n = s_[s_[:, 0] == 1, 1], s_[s_[:, 0] == 0, 1]
    r3[f"log-prob without it in ({lo},{hi}]"] = {"en prise": float(h.mean()), "n": len(h), "other": float(n.mean()), "n other": len(n), "se of difference": float((h.var()/len(h) + n.var()/len(n)) ** .5)}
res["3 ordinary positions: last MLP's effect on a move's logit"] = r3
json.dump(res, open(out + ".json", "w"), indent=1); print(json.dumps(res, indent=1))
