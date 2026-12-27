"""W2 steps 1-2: which heads carry the refutation from the reply's landing square to our move's, and along which direction?

    PYTHONPATH=. python tools/ws_w2.py data/ws/w2_heads.pt
Even cases rank the heads, odd cases check them. Rules in experiments/weightspace/W2_DESIGN.md.
"""
import json
import sys

import chess
import numpy as np
import torch

from pawn.board import encode_fen
from tools.hooked import Hooked

torch.set_grad_enabled(False)


def enc(fens):
    e = [encode_fen(f) for f in fens]
    return torch.tensor(np.stack([x[0] for x in e]).astype(np.int64)), torch.tensor([[int(x[1]), int(x[2])] for x in e])


def ids(f):
    return {m.from_square * 64 + m.to_square for m in chess.Board(f).legal_moves}


def cases(path, extra=()):
    D = [d for d in map(json.loads, open(path)) if d["class"] == "reply"]
    ref = [sorted(ids(d["fen"]) & ids(d["rescue"]) & ids(d["control"]) - {d[k] for k in ("M", "B") + tuple(extra)}) for d in D]
    k = [i for i, r in enumerate(ref) if r]
    return [D[i] for i in k], [ref[i] for i in k]


def rel_logit(P, mv, ref):
    return P[torch.arange(len(P)), mv] - torch.stack([P[i, r].mean() for i, r in enumerate(ref)])


if __name__ == "__main__":
    hk = Hooked("weights/n9_full_ema")
    D, ref = cases("experiments/interp/reply_edits.jsonl")
    N, ar = len(D), torch.arange(len(D))
    M, R = (torch.tensor([d[k] for d in D]) for k in "MR")
    mt, rt = M % 64, R % 64
    LAY = range(5, 12)  # layers 6-12
    bs = 100

    def full(fens):
        b, a = enc(fens)
        P, C, H = [], {l: [] for l in LAY}, {l: [] for l in LAY}
        for i in range(0, N, bs):
            o = hk.run(b[i:i + bs], a[i:i + bs], keep=("resid", "attn", "heads"))
            P.append(o.pol)
            q = torch.arange(len(o.pol))
            for l in LAY:
                y = hk.m.blocks[l].n1(o.resid[(l - 1, "post")])
                v = hk.m.blocks[l].qkv(y).reshape(len(q), 64, 3, hk.H, hk.HD)[:, :, 2]
                m, r = mt[i:i + bs], rt[i:i + bs]
                C[l].append(o.attn[l][q, :, m, r][..., None] * v[q, r])  # what each head brings from R's square to M's
                H[l].append(o.heads[l][q, :, m])
        return b, a, torch.cat(P), {l: torch.cat(x) for l, x in C.items()}, {l: torch.cat(x) for l, x in H.items()}

    _, _, P0, C0, H0 = full([d["fen"] for d in D])
    b, a, P1, C1, H1 = full([d["rescue"] for d in D])
    base = rel_logit(P1, M, ref)
    print(N, "cases; M's logit, original - rescue:", round(float((rel_logit(P0, M, ref) - base).mean()), 2), flush=True)

    def patched(items):
        """M's logit in the rescue run after giving each head in items its original R->M contribution."""
        out = []
        for i in range(0, N, bs):
            bb, aa = b[i:i + bs], a[i:i + bs]
            q, m = torch.arange(len(bb)), mt[i:i + bs]
            by = {}
            for l, h in items:
                by.setdefault(l, []).append(h)

            def fn(l, hs):  # the change in the layer's attention output, added right after it
                def f(x):
                    d = (C0[l] - C1[l])[i:i + bs]
                    x = x.clone()
                    for h in hs:
                        x[q, m] += hk.head_write(l, h, d[:, h])
                    return x
                return f
            out.append(hk.run(bb, aa, resid_patch={(l, "mid"): fn(l, hs) for l, hs in by.items()}).pol)
        return rel_logit(torch.cat(out), M, ref)

    ev = ar % 2 == 0
    E = {}
    for l in LAY:
        for h in range(hk.H):
            E[(l, h)] = patched([(l, h)]) - base
        print("layer", l + 1, [round(float(E[(l, h)][ev].mean()), 3) for h in range(hk.H)], flush=True)
    top = sorted(E, key=lambda k: float(E[k][ev].mean()))[:10]
    keep = []
    for k in top:
        o = E[k][~ev]
        z = float(o.mean() / (o.std() / len(o) ** 0.5))
        print(f"L{k[0] + 1}.{k[1] + 1}: even {float(E[k][ev].mean()):+.3f}, odd {float(o.mean()):+.3f} (z {z:+.1f})")
        if z < -2.5 and len(keep) < 6:
            keep.append(k)
    j = patched(keep) - base
    al = patched(list(E)) - base
    print("kept", [f"L{l + 1}.{h + 1}" for l, h in keep], "together, odd cases:", round(float(j[~ev].mean()), 3), "| all 56 heads:", round(float(al[~ev].mean()), 3))
    V = {}
    for l, h in keep:
        d = (H0[l] - H1[l])[:, h]
        v = d[ev].mean(0)
        V[(l, h)] = v / v.norm()
        print(f"L{l + 1}.{h + 1} direction: even/odd cosine {float(torch.cosine_similarity(d[ev].mean(0), d[~ev].mean(0), 0)):.2f}, share of the difference's energy {float((d[~ev] @ V[(l, h)]).pow(2).sum() / d[~ev].pow(2).sum()):.2f}")
    torch.save(V, sys.argv[1])
