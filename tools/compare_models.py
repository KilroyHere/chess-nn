"""1M vs 9M: the atlas-level measurements side by side, plus representational similarity (CPU).

    PYTHONPATH=. python tools/compare_models.py experiments/interp/compare_1m_9m weights/n9_full_ema weights/l1long_d14_ema

Per model, on the fixed splits (tools/hooked.py):
  biases       agreement with Stockfish without the position table / relation input / both (1,000 test rows)
  layer 1      per layer-1 head: mean ablation vs the (square, piece) lookup substitute (A2), KL and agreement
  probes       per layer, ridge probes on the residual (1,500 dev rows -> 500 test rows): piece on the square
               (accuracy), attacked by the opponent, defended, Stockfish's to-square (AUC), in check (AUC)
  lens         logit lens and a tuned lens (300 steps per layer on 1,500 dev rows): share of 500 test rows whose
               final top move is already top at each layer
And across models: linear CKA between every layer of one and every layer of the other (residual stream
after each layer, tokens of 500 test positions, centred), and how often the two pick the same move.
"""

import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

from pt.relations import relations
from tools.hooked import Hooked, Val, score, splits

torch.set_num_threads(4)
torch.manual_seed(0)
out = sys.argv[1]
paths = sys.argv[2:]
val = Val()
sp = splits(len(val))
TEST, DEV = sp["test"][:1000], sp["dev"][:1500]
BS = 100
log = lambda *a: print(*a, flush=True)


def auc(s, pos):
    o = torch.argsort(s)
    r = torch.empty(len(s), dtype=torch.float64)
    r[o] = torch.arange(1, len(s) + 1, dtype=torch.float64)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ridge_fit(A, Y, lam=1.0):
    A1 = torch.cat([A, torch.ones(len(A), 1, dtype=A.dtype)], 1)
    return torch.linalg.solve(A1.T @ A1 + lam * torch.eye(A1.shape[1], dtype=A.dtype), A1.T @ Y)


def ridge_apply(W, B_):
    return torch.cat([B_, torch.ones(len(B_), 1, dtype=B_.dtype)], 1) @ W


def targets(rows):
    b, _ = val.tensors(rows)
    att = relations(b)[:, 8]
    own, opp = (b >= 1) & (b <= 6), b >= 7
    atk = (att & opp[:, :, None]).any(1)
    best = torch.tensor([val.best(i) for i in rows])
    return {"piece": b, "attacked by opponent": atk, "defended": (att & own[:, :, None]).any(1),
            "Stockfish to-square": F.one_hot(best % 64, 64).bool(), "in check": (atk & (b == 6)).any(1)}


def resid(hk, rows):
    R = None
    with torch.no_grad():
        for i in range(0, len(rows), BS):
            b, a = val.tensors(rows[i:i + BS])
            o = hk.run(b, a, keep=("resid",))
            xs = [o.resid["emb"]] + [o.resid[(li, "post")] for li in range(hk.L)]
            R = [[x] for x in xs] if R is None else [r + [x] for r, x in zip(R, xs)]
    return [torch.cat(r) for r in R]


res = {"models": paths}
Ttr, Tte = targets(DEV), targets(TEST[:500])
g = torch.Generator().manual_seed(1)
str_, ste = torch.randint(0, 64, (len(DEV), 16), generator=g), torch.randint(0, 64, (500, 16), generator=g)
pick = lambda X, s: torch.gather(X, 1, s[:, :, None].expand(-1, -1, X.shape[-1])).reshape(-1, X.shape[-1]).double()
pk = lambda T, s: torch.gather(T.long(), 1, s).reshape(-1)
tests_resid = {}
tops = {}
for path in paths:
    hk = Hooked(path)
    L, H = hk.L, hk.H
    r = {"layers": L, "heads": H, "width": hk.D}
    b_all, a_all = val.tensors(TEST)
    mask, tgt = val.masks(TEST)
    base_pol, _ = hk.batched(b_all, a_all, bs=BS)
    r["agreement"] = score(base_pol, mask, tgt)[0]
    tops[path] = base_pol.masked_fill(~mask, float("-inf")).argmax(1)
    base_lp = torch.log_softmax(base_pol.masked_fill(~mask, float("-inf")), -1)
    kl = lambda pol: float((base_lp.exp() * (base_lp - torch.log_softmax(pol.masked_fill(~mask, float("-inf")), -1)).masked_fill(~mask, 0)).sum(1).mean())
    r["biases"] = {}
    for nm, kw in [("no position table", {"no_pos": True}), ("no relation input", {"no_rel": True}), ("neither", {"no_pos": True, "no_rel": True})]:
        pol, _ = hk.batched(b_all, a_all, bs=BS, **kw)
        r["biases"][nm] = {"agreement": score(pol, mask, tgt)[0], "kl": kl(pol)}
    log(path, "biases", r["biases"])
    # layer-1 lookup test for every layer-1 head
    sum_sp = torch.zeros(H, 64, 13, hk.HD, dtype=torch.float64)
    cnt = torch.zeros(64, 13, dtype=torch.float64)
    sum_all = torch.zeros(H, hk.HD, dtype=torch.float64)
    n = 0
    with torch.no_grad():
        for i in range(0, len(DEV), BS):
            b, a = val.tensors(DEV[i:i + BS])
            h0 = hk.run(b, a, keep=("heads",)).heads[0].double()
            oh = F.one_hot(b, 13).double()
            sum_sp += torch.einsum("bhsd,bsc->hscd", h0, oh)
            cnt += oh.sum(0)
            sum_all += h0.sum((0, 2))
            n += len(b) * 64
    mean_sp = (sum_sp / cnt[None, :, :, None].clamp_min(1)).float()
    mean_all = (sum_all / n).float()
    r["layer1"] = {}
    for h in range(H):
        pm, _ = hk.batched(b_all, a_all, bs=BS, head_patch={(0, h): mean_all[h]})
        pl, _ = hk.batched(b_all, a_all, bs=BS, head_patch={(0, h): mean_sp[h][torch.arange(64)[None], b_all]})
        r["layer1"][f"L1.{h + 1}"] = {"mean ablation": {"agreement": score(pm, mask, tgt)[0], "kl": kl(pm)},
                                     "lookup": {"agreement": score(pl, mask, tgt)[0], "kl": kl(pl)}}
    log(path, "layer1", {k: (round(v["mean ablation"]["kl"], 3), round(v["lookup"]["kl"], 3)) for k, v in r["layer1"].items()})
    # probes per layer
    Rtr, Rte = resid(hk, DEV), resid(hk, TEST[:500])
    tests_resid[path] = Rte
    r["probes"] = {k: [] for k in Ttr}
    for li in range(L + 1):
        A, B_ = pick(Rtr[li], str_), pick(Rte[li], ste)
        mu, sd = A.mean(0), A.std(0) + 1e-6
        A, B_ = (A - mu) / sd, (B_ - mu) / sd
        for k in Ttr:
            if k == "in check":
                Ap, Bp = Rtr[li].double().mean(1), Rte[li].double().mean(1)
                m2, s2 = Ap.mean(0), Ap.std(0) + 1e-6
                W = ridge_fit((Ap - m2) / s2, Ttr[k].double())
                r["probes"][k].append(auc(ridge_apply(W, (Bp - m2) / s2), Tte[k].bool()))
            elif k == "piece":
                W = ridge_fit(A, F.one_hot(pk(Ttr[k], str_), 13).double())
                r["probes"][k].append(float((ridge_apply(W, B_).argmax(1) == pk(Tte[k], ste)).double().mean()))
            else:
                W = ridge_fit(A, pk(Ttr[k], str_).double())
                r["probes"][k].append(auc(ridge_apply(W, B_), pk(Tte[k], ste).bool()))
    log(path, "probes", {k: [round(x, 2) for x in v] for k, v in r["probes"].items()})
    # lens
    with torch.no_grad():
        final_tr = torch.log_softmax(hk.policy_from(Rtr[-1]), -1)
        final_te = hk.policy_from(Rte[-1])
    te_rows = TEST[:500]
    lgl = [torch.tensor(val.legal(i)) for i in te_rows]
    ftop = torch.stack([l_[final_te[k, l_].argmax()] for k, l_ in enumerate(lgl)])
    r["lens"] = {"logit": [], "tuned": []}
    for li in range(1, L + 1):
        A = torch.nn.Linear(hk.D, hk.D)
        torch.nn.init.eye_(A.weight)
        torch.nn.init.zeros_(A.bias)
        if li < L:
            opt = torch.optim.Adam(A.parameters(), lr=1e-3)
            for step in range(300):
                bi = torch.randint(0, len(DEV), (256,))
                loss = F.kl_div(torch.log_softmax(hk.policy_from(A(Rtr[li][bi])), -1), final_tr[bi], log_target=True, reduction="batchmean")
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            for kind, X in [("logit", Rte[li]), ("tuned", A(Rte[li]))]:
                p = hk.policy_from(X)
                t_ = torch.stack([l_[p[k, l_].argmax()] for k, l_ in enumerate(lgl)])
                r["lens"][kind].append(float((t_ == ftop).float().mean()))
    log(path, "lens", r["lens"])
    del Rtr
    res[path] = r


def cka(X, Y):
    X = X.reshape(-1, X.shape[-1]).double()
    Y = Y.reshape(-1, Y.shape[-1]).double()
    X, Y = X - X.mean(0), Y - Y.mean(0)
    xy = (Y.T @ X).norm() ** 2
    return float(xy / ((X.T @ X).norm() * (Y.T @ Y).norm()))


if len(paths) == 2:
    A_, B_ = tests_resid[paths[0]], tests_resid[paths[1]]
    sub = slice(0, 250)  # 250 positions x 64 squares
    res["cka"] = {"rows": f"{paths[0]} layers 0..{len(A_) - 1}", "cols": f"{paths[1]} layers 0..{len(B_) - 1}",
                  "matrix": [[cka(a[sub], b[sub]) for b in B_] for a in A_]}
    res["same top move"] = float((tops[paths[0]] == tops[paths[1]]).float().mean())
    log("cka diag-ish", [round(max(row), 2) for row in res["cka"]["matrix"]])
json.dump(res, open(out + ".json", "w"), indent=1)
log("wrote", out + ".json")
