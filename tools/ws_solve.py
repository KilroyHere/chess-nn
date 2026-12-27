"""E1 / E3: re-solve the policy readout (and optionally the last MLP's output matrix) on cached features.

    PYTHONPATH=. python tools/ws_solve.py E1 1e-6,1e-5 2,3 [iters] [mu]   # ridges, fit shards data/ws/fit_<i>.pt

Objective: mean cross-entropy to Stockfish's distribution over the stored legal moves + ridge * ||(W - W0) / rms(W0)||^2 / n,
solved by L-BFGS from W0. The logit is linear in each matrix given the others. Prints dev agreement, cross-entropy and
regret (win probability lost against Stockfish's best move, moves outside its top five charged the fifth's value).
"""
import glob
import sys
import time

import torch

from pt.model import load

EPS = 1e-5
SCALE = 1e5


def load_feats(paths):
    ds = [torch.load(p) for p in paths]
    sq = 0
    f, t = [], []
    for d in ds:
        f.append(d["f"].long() + sq), t.append(d["t"].long() + sq)
        sq += len(d["x"])
    out = {k: torch.cat([d.pop(k) for d in ds]) for k in ("h", "x", "p", "q", "n")}  # pop: frees each key's parts
    out["f"], out["t"] = torch.cat(f), torch.cat(t)
    out["start"] = torch.cat([torch.zeros(1, dtype=torch.long), out["n"].cumsum(0)])
    out["row"] = torch.repeat_interleave(torch.arange(len(out["n"])), out["n"])
    # squares are stored position by position: first square of each position
    out["sq0"] = torch.cat([torch.minimum(out["f"], out["t"]).new_full((1,), 0), torch.zeros(len(out["n"]), dtype=torch.long)])
    m = torch.zeros(len(out["n"]), dtype=torch.long).scatter_reduce_(0, out["row"], torch.maximum(out["f"], out["t"]), "amax", include_self=False)
    out["sq0"][1:] = m + 1
    N = len(out["n"])
    q = out["q"]
    qmax = torch.full((N,), -1.0).scatter_reduce_(0, out["row"], q.nan_to_num(-1), "amax")
    qmin = torch.full((N,), 2.0).scatter_reduce_(0, out["row"], q.nan_to_num(2), "amin")
    out["reg"] = (qmax[out["row"]] - torch.where(q.isnan(), qmin[out["row"]], q)).clamp_min(0)  # win probability each move loses
    return out


def logits(P, d, a, b):
    """Legal-move logits of positions a..b (flat) and their row index."""
    s0, s1, m0, m1 = int(d["sq0"][a]), int(d["sq0"][b]), int(d["start"][a]), int(d["start"][b])
    if "xn" in d:  # below the readout nothing changes: use the cached final normed vectors
        x = d["xn"][s0:s1].float()
    else:
        x = d["x"][s0:s1].float() + d["h"][s0:s1].float() @ P["down"].T
        x = x / torch.sqrt((x * x).mean(-1, keepdim=True) + EPS / SCALE**2) * P["norm"]
    q, k = x @ P["pq"].T + P["pqb"], x @ P["pk"].T + P["pkb"]
    g = (q[d["f"][m0:m1] - s0] * k[d["t"][m0:m1] - s0]).sum(-1) * q.shape[1] ** -0.5
    return g, d["row"][m0:m1] - a, d["p"][m0:m1]


def ce_sum(g, row, p, B, mu=0.0, reg=None):
    mx = torch.full((B,), -1e30).scatter_reduce_(0, row, g.detach(), "amax")
    lse = torch.zeros(B).index_add_(0, row, torch.exp(g - mx[row])).log() + mx
    lp = g - lse[row]
    if mu:
        return -(p * lp).sum() + mu * (lp.exp() * reg).sum()
    return -(p * lp).sum()


@torch.no_grad()
def cache_xn(P, d, bs=20000):
    """For readout-only edits: replace x and h by the final normed vectors."""
    out = []
    for i in range(0, len(d["x"]), bs):
        x = d["x"][i:i + bs].float() + d["h"][i:i + bs].float() @ P["down"].T
        out.append((x / torch.sqrt((x * x).mean(-1, keepdim=True) + EPS / SCALE**2) * P["norm"]).half())
    d["xn"] = torch.cat(out)
    del d["x"], d["h"]


@torch.no_grad()
def evaluate(P, d, bs=1000):
    N = len(d["n"])
    ce, picks = 0.0, []
    for a in range(0, N, bs):
        b = min(a + bs, N)
        g, row, p = logits(P, d, a, b)
        ce += float(ce_sum(g, row, p, b - a))
        mx = torch.full((b - a,), -1e30).scatter_reduce_(0, row, g, "amax")
        hit = torch.nonzero(g == mx[row])[:, 0]
        first = torch.zeros(b - a, dtype=torch.long).scatter_reduce_(0, row[hit], hit, "amin", include_self=False)
        picks.append(first + int(d["start"][a]))
    pick = torch.cat(picks)
    best = d["p"][pick]
    pm = torch.zeros(N).scatter_reduce_(0, d["row"], d["p"], "amax")
    return {"agree": float((best == pm).float().mean()), "ce": ce / N, "regret": float(d["reg"][pick].mean())}


def params(m):
    return {"down": m.blocks[-1].down.weight.detach().clone(), "norm": m.norm.weight.detach().clone(),
            "pq": m.pq.weight.detach().clone(), "pqb": m.pq.bias.detach().clone(),
            "pk": m.pk.weight.detach().clone(), "pkb": m.pk.bias.detach().clone()}


def solve(P0, d, names, ridge, iters=40, bs=1000, mu=0.0):
    N = len(d["n"])
    rms = {k: P0[k].pow(2).mean().sqrt() for k in names}
    Z = {k: torch.zeros_like(P0[k], requires_grad=True) for k in names}  # W = W0 + rms * Z
    opt = torch.optim.LBFGS(list(Z.values()), lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        tot = 0.0
        for a in range(0, N, bs):
            b = min(a + bs, N)
            P = {**P0, **{k: P0[k] + rms[k] * Z[k] for k in names}}
            g, row, p = logits(P, d, a, b)
            l = ce_sum(g, row, p, b - a, mu, d["reg"][int(d["start"][a]):int(d["start"][b])]) / N
            l.backward()
            tot += float(l.detach())
        r = ridge * sum((z * z).sum() for z in Z.values())
        r.backward()
        return tot + float(r.detach())

    opt.step(closure)
    return {**P0, **{k: (P0[k] + rms[k] * Z[k]).detach() for k in names}}


NAMES = {"E1": ["pq", "pqb", "pk", "pkb"], "E3": ["down", "pq", "pqb", "pk", "pkb"]}

if __name__ == "__main__":
    edit, ridges, ns = sys.argv[1], [float(x) for x in sys.argv[2].split(",")], sys.argv[3].split(",")
    mu = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
    P0 = params(load("weights/n9_full_ema"))
    dev = load_feats(sorted(glob.glob("data/ws/dev_?.pt")))
    fit = load_feats([f"data/ws/fit_{i}.pt" for i in ns])
    if edit == "E1":
        cache_xn(P0, dev), cache_xn(P0, fit)
    print("base dev", evaluate(P0, dev), "fit", evaluate(P0, fit), flush=True)
    for r in ridges:
        t = time.time()
        P = solve(P0, fit, NAMES[edit], r, iters=int(sys.argv[4]) if len(sys.argv) > 4 else 40, mu=mu)
        torch.save(P, f"data/ws/{edit}_{r:g}_mu{mu:g}_{len(fit['n'])}.pt")
        rel = {k: round(float((P[k] - P0[k]).norm() / P0[k].norm()), 3) for k in NAMES[edit]}
        print(f"{edit} ridge {r:g} mu {mu:g} n {len(fit['n'])}: dev {evaluate(P, dev)} fit {evaluate(P, fit)} rel change {rel} {time.time() - t:.0f}s", flush=True)
