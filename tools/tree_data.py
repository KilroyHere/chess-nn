"""Question A data: boards, one-piece edits and layer-8 sparse codes for the 9M and for a random network. CPU, a few minutes.

    PYTHONPATH=. python tools/tree_data.py OUT.npz trained|random
"""
import math, sys, time
import numpy as np, torch
from pt.model import Config, Pawn
from tools.hooked import Hooked, Val, splits
from tools.tree_feats import remove_piece

torch.set_num_threads(2)
out, which = sys.argv[1:3]
val = Val(); S = splits(len(val)); LAYER = 8
hk = Hooked("weights/n9_full_ema")
if which == "random":  # same seed and recipe as the control in tools/sae.py
    torch.manual_seed(123); c = hk.cfg
    hk.m = Pawn(Config(**{k: getattr(c, k) for k in c.__dataclass_fields__})).eval()
    for p in hk.m.parameters(): p.requires_grad_(False)
    m = hk.m; hk.geom = (m.g_orth, m.g_diag, m.g_knight, m.g_king, m.g_pup, m.g_pdown, m.g_between)

class Stop(Exception): pass
def resid(b, a):
    """Residual after layer 8, without running the rest of the network."""
    box = {}
    def f(x): box["x"] = x; raise Stop
    try:
        with torch.no_grad(): hk.run(torch.tensor(b), torch.tensor(a), resid_patch={(LAYER - 1, "post"): f})
    except Stop: pass
    return box["x"]

def train_sae(rows, steps=2500, F=2048, k=32, batch=4096):
    X = torch.cat([resid(val.boards[rows[i:i+200]], val.aux[rows[i:i+200]]).reshape(-1, hk.D) for i in range(0, len(rows), 200)])
    mu, sd = X.mean(0), X.std(0) + 1e-6; X = (X - mu) / sd; torch.manual_seed(0)
    dec = torch.nn.functional.normalize(torch.nn.Linear(hk.D, F).weight.detach(), dim=1); W = dec.clone().requires_grad_(); dec = dec.clone().requires_grad_()
    be = torch.zeros(F, requires_grad=True); bd = X[torch.randperm(len(X))[:20000]].median(0).values.requires_grad_(); opt = torch.optim.Adam([W, be, dec, bd], lr=1e-3); t = time.time()
    for s in range(steps):
        for g in opt.param_groups: g["lr"] = 1e-4 + .45e-3 * (1 + math.cos(math.pi * s / steps))
        x = X[torch.randint(0, len(X), (batch,))]; z = torch.relu((x - bd) @ W.T + be); v, i = z.topk(k, -1)
        xh = torch.zeros_like(z).scatter(-1, i, v) @ dec + bd; loss = ((xh - x) ** 2).sum(-1).mean() / x.var(0).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): dec /= dec.norm(dim=1, keepdim=True)
        if s % 500 == 0 or s == steps - 1: print("sae", s, round(float(loss), 4), round(time.time() - t), "s", flush=True)
    return dict(enc_w=W.detach(), enc_b=be.detach(), b_dec=bd.detach(), mu=mu, sd=sd, k=k)

Z = torch.load("experiments/interp/sae/L8.pt", weights_only=False) if which == "trained" else train_sae(S["dev"][:4000])
W, be, bd, mu, sd = (Z[k].float() for k in ("enc_w", "enc_b", "b_dec", "mu", "sd"))
def codes(b, a):
    I, V = [], []
    for i in range(0, len(b), 200):
        with torch.no_grad(): v, ix = torch.relu(((resid(b[i:i+200], a[i:i+200]) - mu) / sd - bd) @ W.T + be).topk(32, -1)
        I.append(ix.numpy().astype(np.int16)); V.append(v.numpy())
    return np.concatenate(I), np.concatenate(V)
rng = np.random.default_rng(7); D = {}
for n, rows in (("dev", rng.permutation(S["dev"][10000:])[:6000]), ("test", rng.permutation(S["test"])[:1500])):
    b, a = val.boards[rows], val.aux[rows]; eb, ea, sq = remove_piece(b, a, rng)
    for tag, x, y in ((n, b, a), (n + "_edit", eb, ea)):
        t = time.time(); I, V = codes(x, y); D.update({f"{tag}_b": x, f"{tag}_a": y, f"{tag}_i": I, f"{tag}_v": V}); print(tag, len(x), round(time.time() - t), "s", flush=True)
    D[f"{n}_sq"] = sq; D[f"{n}_rows"] = rows
np.savez(out, **D); print("wrote", out, flush=True)
