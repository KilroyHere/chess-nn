"""Items for the LLM pilot (answer-key mechanisms) and the free gate: does our own explanation predict single cases? CPU, ~1 min.

    PYTHONPATH=. python tools/pilot_items.py experiments/interp/pilot_items.jsonl experiments/interp/pilot_gate.json
"""
import csv, json, sys
import chess, numpy as np, torch
from scipy.stats import spearmanr
from pawn.board import encode_fen, uci_to_idx
from tools.hooked import Hooked, Val, board_of, puzzle_split, splits, uci_of
torch.set_num_threads(4); torch.set_grad_enabled(False); rng = np.random.default_rng(21); hk = Hooked("weights/n9_full_ema"); val = Val(); S = splits(len(val)); SQ = chess.square_name; I = []
def add(t, fen, value, rule, naive, **k): I.append({"target": t, "fen": fen, "value": round(float(value), 4), "rule": float(rule), "naive": float(naive), **k})
def enc(fs): e = [encode_fen(f) for f in fs]; return torch.tensor(np.stack([x[0] for x in e]).astype(np.int64)), torch.tensor([[int(x[1]), int(x[2])] for x in e])
def legal(fen): return [m.from_square * 64 + m.to_square for m in chess.Board(fen).legal_moves]
def runs(b, a, **k): return [hk.run(b[i:i+100], a[i:i+100], **{x: (y(slice(i, i+100)) if callable(y) else y) for x, y in k.items()}) for i in range(0, len(b), 100)]

# K1 own queen in danger (L13 head 5), K2 opponent's queen (L3 head 1): mean attention from our pieces to a highlighted square
rows = rng.permutation(S["test"])[:3000]; b, a = val.tensors(rows); A = {"K1": [], "K2": []}
for i in range(0, len(b), 250):
    o = hk.run(b[i:i+250], a[i:i+250], keep=("attn",)); own = ((b[i:i+250] >= 1) & (b[i:i+250] <= 6)).float(); own /= own.sum(1, keepdim=True)
    for k, (l, h) in {"K1": (12, 4), "K2": (2, 0)}.items(): A[k].append(torch.einsum("bq,bqk->bk", own, o.attn[l][:, h]))
A = {k: torch.cat(v).numpy() for k, v in A.items()}; pool = {"K1": ([], [], []), "K2": ([], [], [])}
for r, i in enumerate(rows):
    bd = board_of(val.boards[i], val.aux[i]); q, Q = list(bd.pieces(5, True)), list(bd.pieces(5, False))
    if len(q) == 1:
        z = bool(bd.attackers(False, q[0])); pool["K1"][0 if z else 1].append((r, q[0], z, 1)); c = [s for s, p in bd.piece_map().items() if p.color and p.piece_type not in (5, 6)]
        if c: s = int(rng.choice(c)); pool["K1"][2].append((r, s, 0, 0))
    if len(Q) == 1:
        pool["K2"][0].append((r, Q[0], 1, 1)); c = [s for s, p in bd.piece_map().items() if not p.color and p.piece_type != 5]; s = int(rng.choice(c)); pool["K2"][1].append((r, s, 0, bd.piece_type_at(s) == 4))
        s = int(rng.choice([s for s, p in bd.piece_map().items() if p.color])); pool["K2"][2].append((r, s, 0, 0))
for k, g in pool.items():
    for c in g:
        for j in rng.permutation(len(c))[:60]:
            r, s, ru, na = c[j]; add(k, board_of(val.boards[rows[r]], val.aux[rows[r]]).fen(), A[k][r, s], ru, na, square=SQ(s))

# K3 last MLP: how much it moves a highlighted move against the other legal moves
P = [json.loads(x) for x in open("experiments/interp/sacrifice_pairs.jsonl")]; P = [P[j] for j in rng.permutation(len(P))[:120]]; J = []
for j, d in enumerate(P):
    m = ("sound", "unsound")[j % 2]; J.append((d["fen"], d[m], m == "sound", d["wp_" + m]))
bm, am = val.tensors(rows[:600]); mean = torch.cat([o.mlp_out[hk.L - 1].mean((0, 1), keepdim=True) for o in runs(bm, am, keep=("mlp_out",))]).mean(0, keepdim=True)
b, a = enc([x[0] for x in J]); full = torch.cat([o.pol for o in runs(b, a)]); cut = torch.cat([o.pol for o in runs(b, a, mlp_patch={hk.L - 1: mean})])
for j, (f, m, ok, wp) in enumerate(J):
    g = [x for x in legal(f) if x != m]; d = full[j] - cut[j]; add("K3", f, d[m] - d[g].mean(), ok, wp, move=uci_of(m), engine_win_probability=round(wp, 2))

# K4 / K5: a small edit switches the reply off; how much of the move's rise is lost when one square gets its old contents back after layer 7 / 11
D = [d for d in map(json.loads, open("experiments/interp/reply_edits.jsonl")) if d["class"] == "reply"]; D = [D[j] for j in rng.permutation(len(D))[:240]]
E = {k: enc([d[k] for d in D]) for k in ("fen", "rescue")}; R0 = runs(*E["fen"], keep=("resid",)); base = torch.cat([o.pol for o in runs(*E["rescue"])])
ref = [sorted((set(legal(d["fen"])) & set(legal(d["rescue"]))) - {d["M"], d["B"]}) for d in D]; sc = lambda p: np.array([float(p[j, d["M"]] - p[j, ref[j]].mean()) if ref[j] else np.nan for j, d in enumerate(D)])
kinds = ["reply lands", "move lands", "reply starts", "other piece"]; sq = []
for j, d in enumerate(D):
    k = kinds[j % 4]; used = {d["R"] % 64, d["R"] // 64, d["M"] % 64, d["M"] // 64, d["x"], d["xr"]}; free = [s for s in chess.Board(d["fen"]).piece_map() if s not in used]
    sq.append({"reply lands": d["R"] % 64, "move lands": d["M"] % 64, "reply starts": d["R"] // 64, "other piece": int(rng.choice(free)) if free else d["x"]}[k])
sqt = torch.tensor(sq)
for t, l in (("K4", 6), ("K5", 10)):
    old = torch.cat([o.resid[(l, "post")] for o in R0])
    def patch(s, l=l, old=old):
        def fn(x): x = x.clone(); q = torch.arange(len(x)); x[q, sqt[s]] = old[s][q, sqt[s]]; return x
        return {(l, "post"): fn}
    v = sc(base) - sc(torch.cat([o.pol for o in runs(*E["rescue"], resid_patch=patch)]))
    for j, d in enumerate(D):
        if np.isfinite(v[j]): add(t, d["fen"], v[j], kinds[j % 4] == ("reply lands" if t == "K4" else "move lands"), kinds[j % 4] in ("reply lands", "move lands"), edited=d["rescue"], move=uci_of(d["M"]), engine_reply=uci_of(d["R"]), square=SQ(sq[j]))

# K6 follow-up: drop in the first move's log-probability when one square is blanked after layer 7
lines = {r["PuzzleId"]: r["Moves"].split() for r in csv.DictReader(open("data/puzzles.csv"))}; Z = []
for r in csv.DictReader(open("experiments/interp/mistakes_n9_puzzles.csv")):
    mv = lines[r["puzzle_id"]]
    if r["first_move_ok"] != "1" or len(mv) < 4 or puzzle_split(r["puzzle_id"]) != "test": continue
    bd = chess.Board(r["fen"]); bb, c, e, flip = encode_fen(bd.fen()); x = [uci_to_idx(u, flip) for u in mv[1:4]]; t3 = x[2] % 64
    if t3 in (x[0] // 64, x[0] % 64, x[1] // 64, x[1] % 64): continue
    c = [s for s in range(64) if bb[s] == bb[t3] and s not in {y for z in x for y in (z // 64, z % 64)}]
    if c: Z.append((np.array(bb, dtype=np.int64), 0, x, t3, int(rng.choice(c)), r["fen"]))
Z = [Z[j] for j in rng.permutation(len(Z))[:180]]; b, a = enc([z[5] for z in Z]); s6 = torch.tensor([z[3] if j % 2 else z[4] for j, z in enumerate(Z)])
bm, am = val.tensors(rows[:1000]); X = torch.cat([o.resid[(6, "post")] for o in runs(bm, am, keep=("resid",))]); mu, n = torch.zeros(64, 13, hk.D), torch.zeros(64, 13)
for s in range(64): mu[s].index_add_(0, bm[:, s], X[:, s]); n[s].index_add_(0, bm[:, s], torch.ones(len(bm)))
pm = mu.sum(0) / n.sum(0).clamp_min(1)[:, None]; mu = torch.where(n[..., None] >= 5, mu / n.clamp_min(1)[..., None], pm[None])
def blank(s):
    def fn(x): x = x.clone(); q = torch.arange(len(x)); x[q, s6[s]] = mu[s6[s], b[s][q, s6[s]]]; return x
    return {(6, "post"): fn}
p0, p1 = (torch.cat([o.pol for o in y]) for y in (runs(b, a), runs(b, a, resid_patch=blank)))
for j, z in enumerate(Z):
    f = board_of(b[j].numpy(), a[j].numpy()).fen(); g = legal(f); lp = lambda p: float(p[j, z[2][0]] - torch.logsumexp(p[j, g], 0))
    if z[2][0] in g: add("K6", f, lp(p0) - lp(p1), j % 2, int(b[j, s6[j]]) > 6, move=uci_of(z[2][0]), engine_line=[uci_of(m) for m in z[2]], square=SQ(int(s6[j])))
open(sys.argv[1], "w").write("".join(json.dumps(x) + "\n" for x in I)); res = {}
for t in sorted({x["target"] for x in I}):
    v, r, n = (np.array([x[k] for x in I if x["target"] == t]) for k in ("value", "rule", "naive")); q = lambda z: [round(float(spearmanr(v[j], z[j]).statistic), 3) for j in [np.arange(len(v))]][0]
    bs = [spearmanr(v[j], r[j]).statistic for j in (rng.integers(0, len(v), len(v)) for _ in range(500))]; auc = float((v[r == 1][:, None] > v[r == 0][None]).mean())
    res[t] = {"n": len(v), "mean value, rule yes / no": [round(float(v[r == 1].mean()), 3), round(float(v[r == 0].mean()), 3)], "our rule, Spearman": q(r), "ci": np.percentile(bs, [2.5, 97.5]).round(3).tolist(), "our rule, AUC": round(auc, 3), "naive guess, Spearman": q(n)}; print(t, res[t])
json.dump(res, open(sys.argv[2], "w"), indent=1)
