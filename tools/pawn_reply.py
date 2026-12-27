"""A19: the reply test on Pawn and on ours, and Dubray's blanking test on both. Works on any plain stack (hooks on the blocks). CPU, ~1 min.

    PYTHONPATH=. python tools/pawn_reply.py <weights> <out> [threads]
"""
import json, sys
import chess, numpy as np, torch
from pawn.board import encode_fen
from pt.model import load
from tools.hooked import Val, splits
torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 4); torch.set_grad_enabled(False); src, out = sys.argv[1:3]; m = load(src).float().eval(); L = len(m.blocks); rng = np.random.default_rng(19)
D = [json.loads(x) for x in open("experiments/interp/reply_edits.jsonl")]
def enc(fs): e = [encode_fen(f) for f in fs]; return torch.tensor(np.stack([x[0] for x in e]).astype(np.int64)), torch.tensor([[int(x[1]), int(x[2])] for x in e])
def run(b, a, patch=None, keep=False):
    """policy; patch: (layer, squares (N, k), values (N, k, D)) written after that block"""
    P, K = [], [[] for _ in range(L)]
    for i in range(0, len(b), 140):
        hs = []
        if patch:
            l, s, v = patch
            def hook(mod, inp, o, i=i): o = o.clone(); q = torch.arange(len(o))[:, None]; o[q, s[i:i+140]] = v[i:i+140].to(o.dtype); return o
            hs.append(m.blocks[l].register_forward_hook(hook))
        if keep: hs += [m.blocks[l].register_forward_hook(lambda mod, inp, o, l=l: K[l].append(o.clone())) for l in range(L)]
        P.append(m(b[i:i+140], a[i:i+140])[0].float()); [h.remove() for h in hs]
    return torch.cat(P), [torch.cat(k) for k in K] if keep else None
def legal(f): return [x.from_square * 64 + x.to_square for x in chess.Board(f).legal_moves]
def bs(v, k=2000): v = np.asarray(v, float); return [round(float(v.mean()), 3), *np.percentile(v[rng.integers(0, len(v), (k, len(v)))].mean(1), [2.5, 97.5]).round(3).tolist()]
def ci(a, b): n = len(a); f = lambda j: a[j].sum() / b[j].sum(); return [round(float(f(np.arange(n))), 3), *np.percentile([f(rng.integers(0, n, n)) for _ in range(2000)], [2.5, 97.5]).round(3).tolist()]
N = len(D); ar = torch.arange(N); M, B, Rq = (torch.tensor([d[k] for d in D]) for k in "MBR"); E = {k: enc([d[k] for d in D]) for k in ("fen", "rescue", "control")}; rep = np.array([d["class"] == "reply" for d in D]); res = {"model": src, "layers": L}
pol = {}; pol["fen"], R0 = run(*E["fen"], keep=True); pol["rescue"] = run(*E["rescue"])[0]; pol["control"] = run(*E["control"])[0]
mar = {k: (p[ar, M] - p[ar, B]).numpy().astype(float) for k, p in pol.items()}; d = mar["rescue"] - mar["control"]; w = np.array([x["d_rescue"] - x["d_control"] for x in D])
def sens(j, s): return (d[j].sum() / w[j].sum()) / (d[s].sum() / w[s].sum())
r, s = np.where(rep)[0], np.where(~rep)[0]; res["1 rescue - control, M against the best move"] = {"reply, logits": bs(d[r]), "reply, rises in": bs(d[r] > 0), "static, logits": bs(d[s]), "reply / static per win probability": [round(float(sens(r, s)), 3), *np.percentile([sens(rng.choice(r, len(r)), rng.choice(s, len(s))) for _ in range(2000)], [2.5, 97.5]).round(3).tolist()], "M preferred: original / rescue": [round(float((mar[k][r] > 0).mean()), 3) for k in ("fen", "rescue")]}
# 2. where
C = []
for i, x in enumerate(D):
    used = {x["x"], x["xr"], x["xc"], *(q for k in "MBR" for q in (x[k] // 64, x[k] % 64))}; bo = E["fen"][0][i]; kd = lambda q: (int(bo[q]) > 0) + (int(bo[q]) > 6); z = [q for q in range(64) if q not in used]; y = [q for q in z if kd(q) == kd(x["R"] % 64)]; C.append(int(rng.choice(y or z)))
C = torch.tensor(C); full = (mar["rescue"] - mar["fen"])[r]; res["2 share of M's rise undone by one square's original content"] = {}
for l in range(L):
    row = {}
    for n, q in (("R lands", Rq % 64), ("M lands", M % 64), ("other square", C)): p = run(*E["rescue"], patch=(l, q[:, None], R0[l][ar, q][:, None]))[0]; row[n] = ci((mar["rescue"] - (p[ar, M] - p[ar, B]).numpy())[r], full)
    res["2 share of M's rise undone by one square's original content"][f"after {l+1}"] = row
# 3. blanking, on the original boards of the reply cases
val = Val(); rows = np.random.default_rng(0).permutation(splits(len(val))["dev"])[:1500]; bm, am = val.tensors(rows); mean = [torch.cat([y.mean(0, keepdim=True)]) for y in run(bm, am, keep=True)[1]]
I = [i for i in r]; F = [D[i]["fen"] for i in I]; b, a = E["fen"][0][I], E["fen"][1][I]; lg = [legal(f) for f in F]; base = pol["fen"][I]; top = torch.tensor([g[int(base[j, g].argmax())] for j, g in enumerate(lg)]); nx = []
def opp(f, mv):
    x = chess.Board(f); q = chess.Move(mv // 64, mv % 64)
    if x.piece_type_at(q.from_square) == 1 and q.to_square > 55: q.promotion = 5
    x.push(q); y = x.mirror(); y.ep_square = y.ep_square if y.has_legal_en_passant() else None; return y
def answer(mv):
    ys = [opp(f, int(q)) for f, q in zip(F, mv)]; p = run(*enc([y.fen() for y in ys]))[0]; o = []
    for j, y in enumerate(ys): g = [x.from_square * 64 + x.to_square for x in y.legal_moves]; o.append(g[int(p[j, g].argmax())] if g else -1)
    return [(-1 if q < 0 else (q // 64 ^ 56) * 64 + (q % 64 ^ 56)) for q in o]
mine, them = answer(top), answer(M[I]); lp = lambda p, mv: np.array([float(p[j, mv[j]] - torch.logsumexp(p[j, g], 0)) for j, g in enumerate(lg)])
def ctrl(sq, av):
    o = []
    for j, q in enumerate(sq): bo = b[j]; kd = lambda z: (int(bo[z]) > 0) + (int(bo[z]) > 6); y = [z for z in range(64) if z != q and z not in av[j] and kd(z) == kd(q)]; o.append(int(rng.choice(y or [z for z in range(64) if z not in av[j]])))
    return torch.tensor(o)
okA = np.array([q >= 0 and q % 64 != int(t) % 64 for q, t in zip(mine, top)]); sa = torch.tensor([q % 64 if q >= 0 else 0 for q in mine]); sb = Rq[I] % 64; av = [{int(top[j]) // 64, int(top[j]) % 64, int(M[i]) // 64, int(M[i]) % 64, int(sa[j]), int(sb[j])} for j, i in enumerate(I)]; ca, cb = ctrl(sa.tolist(), av), ctrl(sb.tolist(), av)
res["3 blanking a square: change in log-probability"] = {"n own line / refuted": [int(okA.sum()), len(I)]}; A0, B0 = lp(base, top), lp(base, M[I])
for l in range(L):
    f = lambda q: run(b, a, patch=(l, q[:, None], mean[l][0][q][:, None]))[0]; x = {k: f(q) for k, q in (("a", sa), ("ca", ca), ("b", sb), ("cb", cb))}
    res["3 blanking a square: change in log-probability"][f"after {l+1}"] = {"own top move, its reply's square": bs((lp(x["a"], top) - A0)[okA]), "own top move, control square": bs((lp(x["ca"], top) - A0)[okA]), "refuted M, R's square": bs(lp(x["b"], M[I]) - B0), "refuted M, control square": bs(lp(x["cb"], M[I]) - B0), "refuted M, R's square minus control": bs(lp(x["b"], M[I]) - lp(x["cb"], M[I])), "own top move, reply minus control": bs((lp(x["a"], top) - lp(x["ca"], top))[okA])}
res["4 as the opponent, plays R"] = bs([q == int(Rq[i]) for q, i in zip(them, I)]); json.dump(res, open(out + ".json", "w"), indent=1)
for k, v in res.items(): print(k, v if not isinstance(v, dict) else ""); isinstance(v, dict) and [print("  ", x, json.dumps(y)) for x, y in v.items()]
