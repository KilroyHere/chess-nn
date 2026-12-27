"""Is any existing part of the 9M turned up or down too far?  python tools/ws_gain_report.py gains_*.pt

Uses per-position gradients from ws_gains.py as a measuring instrument (a bound), not to train. Second-order model: gain vector
delta changes cross-entropy by gbar.delta + delta' F delta / 2. delta is solved on half the rows, scored with the other half's gbar and F.
"""
import sys

import torch

ds = [torch.load(f) for f in sys.argv[1:]]
g, s = (torch.cat([d[k] for d in ds]).double() for k in ("g", "s"))
N, L, H, U = len(g), 13, 8, 512
A, B = torch.arange(N) % 2 == 0, torch.arange(N) % 2 == 1
sets = {"heads": range(0, L * H), "MLPs": range(L * H, L * H + L), "heads+MLPs": range(0, L * H + L)}
sets |= {f"units of MLP {l + 1}": range(L * H + L + l * U, L * H + L + (l + 1) * U) for l in range(L)}
sets["all units"] = range(L * H + L, g.shape[1])
print(N, "positions; predicted held-out change in cross-entropy, millinats (negative = better)")


def score(delta, ix):
    x = g[B][:, ix] @ delta + 0.5 * (s[B][:, ix] @ delta) ** 2
    return float(x.mean()) * 1e3, float(x.std() / len(x) ** 0.5) * 1e3


for name, r in sets.items():
    ix = torch.tensor(list(r))
    ga, sa = g[A][:, ix].mean(0), s[A][:, ix]
    n = len(sa)
    out = []
    for ridge in (1, 10, 100):  # x mean Fisher diagonal; solved in the row space when there are more gains than rows
        lam = ridge * float((sa**2).mean())
        F = sa.T @ sa / n if len(ix) <= n else None
        if F is not None:
            d = -torch.linalg.solve(F + lam * torch.eye(len(ix)).double(), ga)
        else:
            K = sa @ sa.T / n + lam * torch.eye(n).double()
            d = -(ga - sa.T @ torch.linalg.solve(K, sa @ ga) / n) / lam
        m, e = score(d, ix)
        out.append(f"ridge {ridge}: {m:+.2f} +/- {e:.2f} (rms change {float(d.pow(2).mean().sqrt()):.3f})")
    print(f"{name:16s}", " | ".join(out))
z = g[:, : L * H + L].mean(0) / (g[:, : L * H + L].std(0) / N**0.5)
print("largest single |z| among 117 heads and MLPs:", round(float(z.abs().max()), 2), "(expect ~2.7-3.0 by chance)")
h = (s[:, : L * H + L] ** 2).mean(0)
best = g[:, : L * H + L].mean(0) ** 2 / (2 * h) * 1e3
i = int(best.argmax())
print("best single gain, in-sample bound:", (f"head L{i // 8 + 1}.{i % 8 + 1}" if i < 104 else f"MLP {i - 103}"), round(float(best[i]), 3), "millinats at gain", round(1 - float(g[:, i].mean() / h[i]), 3))
