"""Cache the inputs of the last MLP's output matrix and of the policy readout, for the squares legal moves use.

    PYTHONPATH=. python tools/ws_feats.py weights/n9_full_ema <fit|dev|test> start end out.pt

Per kept square: x_mid (residual before the last MLP) and h (its hidden activations), both divided by one constant so
float16 holds them (the raw residual reaches 1e6). Final normed vector = RMSNorm(x_mid + down h): scale-free up to eps.
"""
import sys

import numpy as np
import torch

from tools.hooked import Hooked, Val, splits

SCALE = 1e5

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    path, split, a, b, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    hk = Hooked(path)
    if split == "fit":
        d = np.load("data/ws/fit.npz")
        d = {k: d[k][a:b] for k in d.files}
    else:
        v = Val()
        r = splits(len(v))[split][a:b]
        d = {k: getattr(v, k)[r] for k in ("boards", "aux", "moves", "probs", "q", "value")}
    boards, aux = torch.tensor(d["boards"].astype(np.int64)), torch.tensor(d["aux"].astype(np.int64))
    moves = torch.tensor(d["moves"].astype(np.int64))
    ok = moves < 4096
    L = hk.L - 1
    X, H, F_, T_, base = [], [], [], [], 0
    for i in range(0, len(boards), 128):
        o = hk.run(boards[i:i + 128], aux[i:i + 128], keep=("resid", "mlp"))
        m, k = moves[i:i + 128], ok[i:i + 128]
        B = len(m)
        row = torch.arange(B)[:, None].expand_as(m)
        f, t = (row * 64 + m // 64)[k], (row * 64 + m % 64)[k]
        used = torch.zeros(B * 64, dtype=torch.bool)
        used[f] = used[t] = True
        idx = used.cumsum(0) - 1 + base
        F_.append(idx[f]), T_.append(idx[t])
        base += int(used.sum())
        X.append((o.resid[(L, "mid")].reshape(-1, hk.D)[used] / SCALE).half())
        H.append((o.mlp[L].reshape(B * 64, -1)[used] / SCALE).half())
    H = torch.cat(H)
    assert torch.isfinite(H).all() and torch.isfinite(torch.cat(X)).all()
    n = ok.sum(1)
    p = torch.tensor(d["probs"].astype(np.float32))
    torch.save({"x": torch.cat(X), "h": H, "f": torch.cat(F_).int(), "t": torch.cat(T_).int(), "n": n,
                "p": (p / p.sum(1, keepdim=True).clamp_min(1e-9))[ok], "q": torch.tensor(d["q"].astype(np.float32))[ok],
                "m": moves[ok].short(), "hmax": H.abs().max()}, out)
