"""Paired table from ws_eval.py slices:  python tools/ws_table.py slice_*.pt"""
import sys

import torch

ds = [torch.load(f) for f in sys.argv[1:]]
R = {k: torch.cat([d[k] for d in ds]) for k in ds[0]}
b = R["base"]
print(f"{len(b)} positions; base agreement {b[:, 0].mean():.2%}, cross-entropy {b[:, 1].mean():.4f}, regret {b[:, 2].mean():.5f}")
for k, x in R.items():
    if k != "base":
        d = (x - b)[:, :3] * torch.tensor([100, 1000, 1000.0])
        m, s = d.mean(0), d.std(0) / len(d) ** 0.5
        print(f"{k[-60:]:60s} agree {m[0]:+.2f}+/-{s[0]:.2f} pt | CE {m[1]:+.2f}+/-{s[1]:.2f} mnat | regret {m[2]:+.3f}+/-{s[2]:.3f} e-3 | moves changed {(x[:, 3] != b[:, 3]).float().mean():.1%}")
