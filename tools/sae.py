"""Sparse autoencoders on the residual stream (CPU-sized): TopK SAEs (Gao et al. 2024) on standardised residuals.

    PYTHONPATH=. python tools/sae.py weights/n9_full_ema experiments/interp/sae "4,8,12" [n_dev_positions]

Per layer (1-based, residual after that layer):
  data       residuals of `n_dev_positions` 'dev' positions x 64 squares, standardised per dimension with the dev
             mean and standard deviation (the 9M residual reaches ~1e6; float32 throughout)
  model      x_hat = W_dec topk(W_enc (x - b_dec) + b_enc) + b_dec, F = 2048 latents, k = 32, decoder rows unit norm
  training   Adam 1e-3 -> 1e-4 (cosine), batch 4096 tokens, STEPS steps; dead latents counted on held-out tokens
  scores     on 1,000 'test' positions: fraction of variance unexplained (FVU); spliced into the network (the
             residual at that layer replaced by the reconstruction, un-standardised) -> agreement with
             Stockfish and KL from the intact policy, next to the same splice with a 32-component PCA and with
             the dev mean; concept matching: for 16 square labels, the best single latent's AUC (label covered
             if >= 0.9), and per alive latent its best label
  control    the same recipe on a randomly initialised network of the same architecture (layer 8 only):
             concept matching there is what a dictionary finds in the board encoding alone
  outputs    <out>/L<layer>.pt (fp16 weights + standardisation), <out>/L<layer>_top.json (top-activating
             (row, square, activation) per latent on test positions, for labelling in Phase B), <out>/summary.json
"""

import json
import math
import os
import sys
import time

import chess
import numpy as np
import torch
import torch.nn.functional as F

from pt.model import Config, Pawn
from pt.relations import relations
from tools.hooked import Hooked, Val, board_of, score, splits

torch.set_num_threads(4)
torch.manual_seed(0)
src, outdir, layers = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
NDEV = int(sys.argv[4]) if len(sys.argv) > 4 else 10000
NTEST = int(os.environ.get("SAE_NTEST", 1000))
FEAT, K, STEPS, BATCH = 2048, 32, int(os.environ.get("SAE_STEPS", 2500)), 4096
os.makedirs(outdir, exist_ok=True)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
val = Val()
sp = splits(len(val))
DEV, TEST = sp["dev"][:NDEV], sp["test"][:NTEST]


def collect(hk, rows, lys):
    R = {l: [] for l in lys}
    with torch.no_grad():
        for i in range(0, len(rows), 200):
            b, a = val.tensors(rows[i:i + 200])
            o = hk.run(b, a, keep=("resid",))
            for l in lys:
                R[l].append(o.resid[(l - 1, "post")].reshape(-1, hk.D))
    return {l: torch.cat(v) for l, v in R.items()}


class SAE(torch.nn.Module):
    def __init__(self, d, f, k):
        super().__init__()
        self.k = k
        self.enc = torch.nn.Linear(d, f)
        self.dec = torch.nn.Parameter(self.enc.weight.detach().clone())  # (f, d), tied init
        with torch.no_grad():
            self.dec /= self.dec.norm(dim=1, keepdim=True)
            self.enc.weight.copy_(self.dec)
        self.b_dec = torch.nn.Parameter(torch.zeros(d))

    def codes(self, x):
        z = F.relu(self.enc(x - self.b_dec))
        v, i = z.topk(self.k, -1)
        return torch.zeros_like(z).scatter_(-1, i, v)

    def forward(self, x):
        c = self.codes(x)
        return c @ self.dec + self.b_dec, c


def train(X):
    sae = SAE(X.shape[1], FEAT, K)
    with torch.no_grad():
        sae.b_dec.copy_(X[torch.randperm(len(X))[:20000]].median(0).values)
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    for step in range(STEPS):
        lr = 1e-4 + 0.5 * (1e-3 - 1e-4) * (1 + math.cos(math.pi * step / STEPS))
        for g_ in opt.param_groups:
            g_["lr"] = lr
        xb = X[torch.randint(0, len(X), (BATCH,))]
        xh, _ = sae(xb)
        loss = ((xh - xb) ** 2).sum(-1).mean() / (xb.var(0).sum())
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            sae.dec /= sae.dec.norm(dim=1, keepdim=True)
        if step % 500 == 0:
            log(f"  step {step} normalised mse {float(loss):.4f}")
    return sae


def labels(rows):
    """(N*64, n_labels) bool square labels for test rows, and their names."""
    b, _ = val.tensors(rows)
    rel = relations(b)
    att = rel[:, 8]
    own, opp = (b >= 1) & (b <= 6), b >= 7
    atk_by_opp = (att & opp[:, :, None]).any(1)
    def_by_own = (att & own[:, :, None]).any(1)
    atk_by_own = (att & own[:, :, None]).any(1)
    def_by_opp = (att & opp[:, :, None]).any(1)
    best = torch.tensor([val.best(i) for i in rows])
    pinned = torch.zeros_like(own)
    for n_, i in enumerate(rows):
        bd = board_of(val.boards[i], val.aux[i])
        for sq in chess.SquareSet(bd.occupied_co[chess.WHITE]):
            if bd.is_pinned(chess.WHITE, sq):
                pinned[n_, sq] = True
    L_ = {"own pawn": b == 1, "own knight": b == 2, "own bishop": b == 3, "own rook": b == 4, "own queen": b == 5, "own king": b == 6,
          "opponent pawn": b == 7, "opponent knight": b == 8, "opponent bishop": b == 9, "opponent rook": b == 10, "opponent queen": b == 11,
          "opponent king": b == 12, "empty": b == 0,
          "attacked by opponent": atk_by_opp, "defended by own": def_by_own,
          "own piece hanging (attacked, undefended)": own & atk_by_opp & ~def_by_own & (b != 6),
          "opponent piece hanging (attacked by us, undefended)": opp & atk_by_own & ~def_by_opp & (b != 12),
          "own piece pinned to the king": pinned,
          "own king in check": (b == 6) & atk_by_opp,
          "Stockfish from-square": F.one_hot(best // 64, 64).bool(), "Stockfish to-square": F.one_hot(best % 64, 64).bool()}
    names = list(L_)
    return torch.stack([L_[n].reshape(-1) for n in names], 1), names


def auc_matrix(acts, lab):
    """AUC of each latent's activation for each label: (F, n_labels). Ties broken by rank average via argsort."""
    n = acts.shape[0]
    out_ = torch.zeros(acts.shape[1], lab.shape[1])
    pos = lab.float()
    npos = pos.sum(0)
    nneg = n - npos
    for f0 in range(0, acts.shape[1], 256):
        a = acts[:, f0:f0 + 256]
        r = a.argsort(0).argsort(0).float() + 1  # ranks (ties not averaged: zeros get arbitrary order)
        # average ranks for the many exact zeros: all zero activations share the mean rank of the zero block
        z = a == 0
        nz = z.sum(0).float()
        r = torch.where(z, (nz + 1) / 2, r)
        out_[f0:f0 + 256] = ((r.T @ pos) - npos * (npos + 1) / 2) / (npos * nneg).clamp_min(1)
    return out_


hk = Hooked(src)
summary = {"model": src, "latents": FEAT, "k": K, "steps": STEPS, "dev positions": NDEV, "test positions": NTEST, "layers": {}}
lab, lab_names = labels(TEST)
log("labels", {n: int(lab[:, j].sum()) for j, n in enumerate(lab_names)})
b_te, a_te = val.tensors(TEST)
mask, tgt = val.masks(TEST)
base_pol, _ = hk.batched(b_te, a_te, bs=200)
base_lp = torch.log_softmax(base_pol.masked_fill(~mask, float("-inf")), -1)


def splice_eval(layer, fn):
    pols = []
    with torch.no_grad():
        for i in range(0, NTEST, 200):
            pols.append(hk.run(b_te[i:i + 200], a_te[i:i + 200], resid_patch={(layer - 1, "post"): fn}).pol)
    p = torch.cat(pols)
    lp = torch.log_softmax(p.masked_fill(~mask, float("-inf")), -1)
    return {"agreement": score(p, mask, tgt)[0], "kl": float((base_lp.exp() * (base_lp - lp).masked_fill(~mask, 0)).sum(1).mean())}


def run_layer(hk_, layer, tag, eval_splice=True):
    log(f"{tag} layer {layer}: collecting")
    Xd = collect(hk_, DEV, [layer])[layer]
    mu, sd = Xd.mean(0), Xd.std(0) + 1e-6
    Xd = (Xd - mu) / sd
    sae = train(Xd)
    Xt = (collect(hk_, TEST, [layer])[layer] - mu) / sd
    with torch.no_grad():
        xh, c = sae(Xt)
        fvu = float(((xh - Xt) ** 2).sum() / ((Xt - Xt.mean(0)) ** 2).sum())
    alive = (c > 0).any(0)
    r = {"fvu": fvu, "alive latents": int(alive.sum()), "mean active per token": float((c > 0).float().sum(1).mean())}
    A = auc_matrix(c, lab)  # (F, labels)
    best_lab = A.max(0)
    r["best latent AUC per label"] = {n: float(best_lab.values[j]) for j, n in enumerate(lab_names)}
    r["labels covered (best AUC >= 0.9)"] = int((best_lab.values >= 0.9).sum())
    al = A[alive]
    r["alive latents whose best label AUC >= 0.9"] = float((al.max(1).values >= 0.9).float().mean())
    r["alive latents whose best label AUC >= 0.75"] = float((al.max(1).values >= 0.75).float().mean())
    if eval_splice:
        Xd_raw = None
        U, S_, V = torch.pca_lowrank(Xd[torch.randperm(len(Xd))[:100000]], q=K, center=True)
        mean_d = Xd.mean(0)

        def sae_fn(x):
            z = (x.reshape(-1, x.shape[-1]) - mu) / sd
            with torch.no_grad():
                zh, _ = sae(z)
            return (zh * sd + mu).reshape(x.shape)

        def pca_fn(x):
            z = (x.reshape(-1, x.shape[-1]) - mu) / sd
            zc = z - mean_d
            zh = zc @ V @ V.T + mean_d
            return (zh * sd + mu).reshape(x.shape)

        r["splice: SAE reconstruction"] = splice_eval(layer, sae_fn)
        r["splice: 32-component PCA"] = splice_eval(layer, pca_fn)
        r["splice: dev mean"] = splice_eval(layer, lambda x: (mu.expand_as(x.reshape(-1, x.shape[-1]))).reshape(x.shape).clone())
        torch.save({"enc_w": sae.enc.weight.half(), "enc_b": sae.enc.bias.half(), "dec": sae.dec.detach().half(), "b_dec": sae.b_dec.detach().half(),
                    "mu": mu, "sd": sd, "k": K, "layer": layer, "model": src}, f"{outdir}/L{layer}.pt")
        top = {}
        for f_ in alive.nonzero().flatten().tolist():
            v, i = c[:, f_].topk(20)
            top[f_] = [(int(TEST[int(j) // 64]), int(j) % 64, float(x)) for x, j in zip(v, i) if x > 0]
        best_for_latent = {f_: (lab_names[int(A[f_].argmax())], float(A[f_].max())) for f_ in alive.nonzero().flatten().tolist()}
        json.dump({"note": "per latent: top-activating (val row, square in the side-to-move frame a1=0, activation) on test positions; best matching label and its AUC",
                   "top": top, "best_label": best_for_latent}, open(f"{outdir}/L{layer}_top.json", "w"))
    log(tag, layer, {k: v for k, v in r.items() if k != "best latent AUC per label"})
    return r


for layer in layers:
    summary["layers"][layer] = run_layer(hk, layer, "trained")
# control: a randomly initialised network of the same architecture
rnd = Hooked.__new__(Hooked)
torch.manual_seed(123)
cfg = hk.cfg
rnd.m = Pawn(Config(**{k: getattr(cfg, k) for k in cfg.__dataclass_fields__})).eval()
for p_ in rnd.m.parameters():
    p_.requires_grad_(False)
rnd.cfg, rnd.L, rnd.H, rnd.D, rnd.HD, rnd.geom, rnd.name = cfg, hk.L, hk.H, hk.D, hk.HD, (rnd.m.g_orth, rnd.m.g_diag, rnd.m.g_knight, rnd.m.g_king, rnd.m.g_pup, rnd.m.g_pdown, rnd.m.g_between), "random init"
ctrl_layer = 8 if 8 in layers else layers[len(layers) // 2]
summary["random-init control"] = {ctrl_layer: run_layer(rnd, ctrl_layer, "random-init", eval_splice=False)}
json.dump(summary, open(f"{outdir}/summary.json", "w"), indent=1)
log("wrote", f"{outdir}/summary.json")
