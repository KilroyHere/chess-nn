"""A13 harder test (added after seeing part 2): moves the network was seriously considering before its last MLP. (CPU, ~1 min)

    PYTHONPATH=. python tools/safety_tempting.py weights/n9_full_ema experiments/interp/safety_tempting_n9

'test' rows 2,000-6,000. Tempting = probability >= 0.10 with the last MLP mean-ablated. Every tempting sacrifice (SEE <= -1) and an equal random sample of
tempting non-sacrifices is scored by Stockfish 16 (depth 12) against the best move: sound = loses < 0.03 win probability, unsound >= 0.10.
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import chess, chess.engine, numpy as np, torch
from pawn.board import cp_to_wp
from tools.hooked import Hooked, Val, board_of, splits
from tools.sacrifice_data import is_sac, mv_of

def loss(jobs):
    e = chess.engine.SimpleEngine.popen_uci("/usr/games/stockfish"); e.configure({"Threads": 1, "Hash": 16}); memo, out = {}, []
    def wp(fen, m):
        if (fen, m) not in memo:
            bd = chess.Board(fen); bd.push_uci(m)
            if bd.is_game_over(): memo[fen, m] = 1. if bd.is_checkmate() else .5
            else:
                s = e.analyse(bd, chess.engine.Limit(depth=12))["score"].pov(not bd.turn); memo[fen, m] = float(s.mate() > 0) if s.is_mate() else cp_to_wp(s.score())
        return memo[fen, m]
    for f, m, b in jobs: out.append(max(0., wp(f, b) - wp(f, m)))
    e.quit(); return out

if __name__ == "__main__":
    torch.set_num_threads(3); src, out = sys.argv[1:3]; hk = Hooked(src); L = hk.L; val = Val(); sp = splits(len(val)); rng = np.random.default_rng(0)
    with torch.no_grad(): mm = torch.cat([hk.run(*val.tensors(sp["dev"][i:i+100]), keep=("mlp_out",)).mlp_out[L-1] for i in range(0, 500, 100)]).mean((0, 1))
    rows = sp["test"][2000:6000]; b, a = val.tensors(rows); R = []
    with torch.no_grad():
        for i in range(0, len(rows), 100):
            o = hk.run(b[i:i+100], a[i:i+100], keep=("mlp_out", "resid")); p1 = hk.policy_from(o.resid[(L-1, "mid")] + mm)
            for k in range(len(p1)):
                r = int(rows[i+k]); g = torch.tensor(val.legal(r)); q0, q1 = o.pol[k, g], p1[k, g]; l0, l1 = torch.log_softmax(q0, 0), torch.log_softmax(q1, 0)
                for j in (l1 > np.log(.1)).nonzero().flatten().tolist():
                    R.append((r, int(g[j]), float(l1[j]), float(l0[j]), float((q0[j] - q0.mean()) - (q1[j] - q1.mean()))))
    bd = {}; rec = []
    for r, i, l1, l0, d in R:
        if r not in bd: bd[r] = board_of(val.boards[r], val.aux[r])
        m = mv_of(bd[r], i); rec.append((is_sac(bd[r], m), l1, l0, d, bd[r].fen(), m.uci(), mv_of(bd[r], val.best(r)).uci(), r))
    s_ = [x for x in rec if x[0]]; o_ = [x for x in rec if not x[0]]; n = len(s_); o_ = [o_[i] for i in rng.choice(len(o_), max(n, 800), replace=False)]; X = s_ + o_
    with ProcessPoolExecutor(4) as ex: ls = list(ex.map(loss, [[x[4:7] for x in X[k::4]] for k in range(4)]))
    z = np.zeros(len(X)); [z.__setitem__(slice(k, None, 4), ls[k]) for k in range(4)]
    A = np.array([[x[0], x[1], x[2], x[3]] for x in X], float); snd, uns = z < .03, z >= .10; res = {"model": src, "tempting sacrifices": n, "tempting others sampled": len(o_)}
    auc = lambda s, u: float(((s[:, None] > u[None]).mean() + .5 * (s[:, None] == u[None]).mean())); pid = np.array([x[7] for x in X])
    for nm, g in (("sacrifice", A[:, 0] == 1), ("other", A[:, 0] == 0)):
        s, u = np.where(g & snd)[0], np.where(g & uns)[0]; bs = lambda f: np.percentile([f(rng.choice(s, len(s)), rng.choice(u, len(u))) for _ in range(500)], [2.5, 97.5]).round(3).tolist()
        F = {"AUC sound vs unsound, before last MLP": lambda i, j: auc(A[i, 1], A[j, 1]), "AUC after": lambda i, j: auc(A[i, 2], A[j, 2]), "AUC change": lambda i, j: auc(A[i, 2], A[j, 2]) - auc(A[i, 1], A[j, 1]),
             "last MLP effect, sound": lambda i, j: A[i, 3].mean(), "last MLP effect, unsound": lambda i, j: A[j, 3].mean(), "probability before -> after, sound": None}
        res[nm] = {"sound": len(s), "unsound": len(u), "share unsound": round(float(uns[g].mean()), 3), **{k: [round(float(f(s, u)), 3), bs(f)] for k, f in F.items() if f},
                   "mean probability before -> after": {"sound": np.exp(A[s, 1:3]).mean(0).round(3).tolist(), "unsound": np.exp(A[u, 1:3]).mean(0).round(3).tolist()}}
    print(json.dumps(res, indent=1)); json.dump(res, open(out + ".json", "w"), indent=1)
