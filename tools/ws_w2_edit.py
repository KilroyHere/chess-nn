"""W2 steps 3-5.   PYTHONPATH=. python tools/ws_w2_edit.py signal START END out.pt     calibration of the signal (report: ws_bias.py)
                  PYTHONPATH=. python tools/ws_w2_edit.py make                        write data/ws/n9_W2_*.safetensors
                  PYTHONPATH=. python tools/ws_w2_edit.py mech                        A15b's 148 cases, original boards: move minus twin
"""
import sys

import numpy as np
import torch

from pt.model import load, save
from tools.hooked import Hooked
from tools.ws_w2 import cases, enc

torch.set_grad_enabled(False)
V = torch.load("data/ws/w2_heads.pt")
SPECS = {"a0.25": (0.25, None), "a0.5": (0.5, None), "a1": (1.0, None), "a-0.5": (-0.5, None), "rnd0": (0.5, 0), "rnd1": (0.5, 1), "rnd2": (0.5, 2)}


def edit(m, a, seed):
    g = torch.Generator().manual_seed(seed or 0)
    for (l, h), v in V.items():
        if seed is not None:
            v = torch.randn(len(v), generator=g)
            v = v / v.norm()
        W, k = m.blocks[l].proj.weight.data, len(v)
        w = W[:, h * k:(h + 1) * k]
        W[:, h * k:(h + 1) * k] = w + a * torch.outer(w @ v, v)
    return m


if sys.argv[1] == "signal":
    torch.set_num_threads(1)
    a, z = int(sys.argv[2]), int(sys.argv[3])
    d = np.load("data/ws/fit.npz")
    B, A, M, P = (d[k][a:z].astype(t) for k, t in (("boards", np.int64), ("aux", np.int64), ("moves", np.int64), ("probs", np.float32)))
    hk = Hooked("weights/n9_full_ema")
    F, G, T, R = [], [], [], []
    for i in range(0, z - a, 100):
        o = hk.run(torch.tensor(B[i:i + 100]), torch.tensor(A[i:i + 100]), keep=("heads",))
        S = torch.stack([o.heads[l][:, h] @ v for (l, h), v in V.items()], -1)  # (B, 64, heads)
        r, c = np.nonzero(M[i:i + 100] < 4096)
        mv = torch.tensor(M[i:i + 100][r, c])
        F.append(S[r, mv % 64]), G.append(o.pol[r, mv]), T.append(torch.tensor(P[i:i + 100][r, c])), R.append(torch.tensor(r) + i)
    torch.save({"F": torch.cat(F), "g": torch.cat(G), "p": torch.cat(T), "r": torch.cat(R), "n": z - a}, sys.argv[4])
elif sys.argv[1] == "make":
    for n, (a, s) in SPECS.items():
        save(edit(load("weights/n9_full_ema"), a, s), f"data/ws/n9_W2_{n}")
else:
    D, _ = cases("experiments/interp/deeper_twins.jsonl", ("T",))
    b, a = enc([d["fen"] for d in D])
    M, T = (torch.tensor([d[k] for d in D]) for k in "MT")
    ar = torch.arange(len(D))
    mg = lambda m: (lambda p: p[ar, M] - p[ar, T])(m(b, a)[0])
    m0 = mg(load("weights/n9_full_ema"))
    print(f"{len(D)} cases; unedited: refuted move minus twin {m0.mean():+.3f}, refuted move preferred in {(m0 > 0).float().mean():.1%}")
    for n in SPECS:
        x = mg(load(f"data/ws/n9_W2_{n}"))
        e = x - m0
        print(f"{n:6s} change {e.mean():+.3f} +/- {1.96 * e.std() / len(e) ** 0.5:.3f} (95%), preferred in {(x > 0).float().mean():.1%}")
