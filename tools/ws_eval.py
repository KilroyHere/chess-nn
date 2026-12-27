"""Exact dev/test evaluation of weight edits; per-position results saved so every comparison is paired.

    PYTHONPATH=. python tools/ws_eval.py <dev|test> START END out.pt "edit" ["edit" ...]
An edit is "base" or comma-joined parts: "L2.5=0.7" scales one head's output weights (its 32 columns of proj),
"M13=0.9" an MLP output, "file:PATH" a checkpoint. Forward passes only.
"""
import sys

import torch

from pt.model import load
from tools.hooked import Val, splits


def apply(m, spec):
    if spec == "base":
        return m
    for part in spec.split(","):
        k, v = part.split("=")
        v = float(v)
        if k[0] == "L":
            l, h = (int(x) - 1 for x in k[1:].split("."))
            d = m.cfg.dim // m.cfg.heads
            m.blocks[l].proj.weight.data[:, h * d:(h + 1) * d] *= v
        else:
            m.blocks[int(k[1:]) - 1].down.weight.data *= v
    return m


@torch.no_grad()
def measure(m, val, rows, bs=128):
    out = []
    for i in range(0, len(rows), bs):
        r = rows[i:i + bs]
        pol = m(*val.tensors(r))[0]
        mask, tgt = val.masks(r)
        lp = torch.log_softmax(pol.masked_fill(~mask, float("-inf")), -1)
        pick = lp.argmax(1)
        ce = -(tgt * lp.masked_fill(~mask, 0)).sum(1)
        mv, q = torch.tensor(val.moves[r]), torch.tensor(val.q[r])
        qmax, qmin = q.nan_to_num(-1).amax(1), q.nan_to_num(2).amin(1)
        qp = torch.where(mv == pick[:, None], q.nan_to_num(-5), torch.tensor(-9.0)).amax(1)
        qp = torch.where(qp < -1, qmin, qp)
        out.append(torch.stack([(pick == tgt.argmax(1)).float(), ce, qmax - qp, pick.float()], 1))
    return torch.cat(out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    split, a, b, path = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    val = Val()
    rows = splits(len(val))[split][a:b]
    res = {}
    for spec in sys.argv[5:]:
        m = load(spec[5:]) if spec.startswith("file:") else apply(load("weights/n9_full_ema"), spec)
        res[spec] = measure(m, val, rows)
    torch.save(res, path)
