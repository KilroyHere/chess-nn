"""E2: solve multiplicative gains on existing parts by damped Gauss-Newton (natural-gradient) steps.

Collect (one process per slice):  PYTHONPATH=. python tools/ws_gains.py collect fit START END out.pt
Every position gets its own copy of the gains, so one backward pass gives that position's gradient. Two gradients are kept:
g = d CE(Stockfish) / d gains, and s = d(-log p(sampled move)) / d gains with the move sampled from the model's own policy,
whose second moment is the Fisher matrix (= the Gauss-Newton Hessian of the softmax loss).
Gains: 13 x 8 heads, 13 MLPs, 13 x 512 MLP hidden units, in that order.
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from pt.model import REL_IDX
from pt.relations import relations
from tools.hooked import Hooked, Val, splits


def forward(hk, boards, aux, gh, gm, gu):
    """gh (B, L, H), gm (B, L), gu (B, L, hidden): multipliers on head outputs, MLP outputs and MLP hidden units."""
    m, H, HD, B = hk.m, hk.H, hk.HD, len(boards)
    x = m.piece(boards) + m.square
    x = x + (m.castle(aux[:, 0]) + m.ep(aux[:, 1]))[:, None]
    rel = relations(boards, hk.geom).float()
    for li, b in enumerate(m.blocks):
        q, k, v = b.qkv(b.n1(x)).reshape(B, 64, 3, H, HD).permute(2, 0, 3, 1, 4)
        q, k = b.qn(q), b.kn(k)
        bias = b.rel.reshape(H, 225)[:, REL_IDX].reshape(1, H, 64, 64) + b.rel_graph_bias(q, rel)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias) * gh[:, li, :, None, None]
        x = x + b.proj(a.transpose(1, 2).reshape(B, 64, -1))
        g, u = b.up(b.n2(x)).chunk(2, dim=-1)
        x = x + b.down(F.silu(g) * u * gu[:, li, None]) * gm[:, li, None, None]
    return hk.heads_out(x)[0]


def rows_of(split, a, b):
    if split == "fit":
        d = np.load("data/ws/fit.npz")
        d = {k: d[k][a:b] for k in ("boards", "aux", "moves", "probs")}
    else:
        v = Val()
        r = splits(len(v))[split][a:b]
        d = {k: getattr(v, k)[r] for k in ("boards", "aux", "moves", "probs")}
    mv = torch.tensor(d["moves"].astype(np.int64))
    p = torch.tensor(d["probs"].astype(np.float32))
    return torch.tensor(d["boards"].astype(np.int64)), torch.tensor(d["aux"].astype(np.int64)), mv, p / p.sum(1, keepdim=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(int(sys.argv[3]))
    hk = Hooked("weights/n9_full_ema")
    bo, au, mv, p = rows_of(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    G, S = [], []
    for i in range(0, len(bo), 64):
        B = len(bo[i:i + 64])
        gs = [torch.ones(B, hk.L, hk.H), torch.ones(B, hk.L), torch.ones(B, hk.L, hk.m.blocks[0].down.in_features)]
        for t in gs:
            t.requires_grad_(True)
        pol = forward(hk, bo[i:i + 64], au[i:i + 64], *gs)
        ok = mv[i:i + 64] < 4096
        lp = torch.log_softmax(pol.gather(1, mv[i:i + 64].clamp_max(4095)).masked_fill(~ok, -1e9), -1)
        smp = torch.multinomial(lp.detach().exp(), 1)
        g = torch.autograd.grad(-(p[i:i + 64] * lp).sum(), gs, retain_graph=True)
        s = torch.autograd.grad(-lp.gather(1, smp).sum(), gs)
        G.append(torch.cat([t.reshape(B, -1) for t in g], 1))
        S.append(torch.cat([t.reshape(B, -1) for t in s], 1))
    torch.save({"g": torch.cat(G), "s": torch.cat(S)}, sys.argv[5])
