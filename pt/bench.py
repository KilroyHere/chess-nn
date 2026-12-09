"""Training-step throughput (forward + backward, compiled, batch 1024) for a few attention variants.

    python -m pt.bench --heads 8 --rel-bias          -> prints one JSON line per variant
"""

import argparse
import json
import time

import torch

import pt.model as pm
from pt.model import Config, Pawn


def bench(cfg, pad, steps=60, batch=1024):
    pm.PAD_HEADS = pad
    torch.manual_seed(0)
    m = Pawn(cfg).cuda()
    f = torch.compile(m)
    b = torch.randint(0, 13, (batch, 64), device="cuda")
    a = torch.zeros(batch, 2, dtype=torch.long, device="cuda")
    for i in range(steps + 15):
        if i == 15:
            torch.cuda.synchronize()
            t = time.time()
        out = f(b, a, with_q=cfg.q_head)
        sum(o.float().mean() for o in out).backward()
    torch.cuda.synchronize()
    return steps * batch / (time.time() - t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--rel-bias", action="store_true")
    ap.add_argument("--q-head", action="store_true")
    args = ap.parse_args()
    cfg = Config(heads=args.heads, rel_bias=args.rel_bias, q_head=args.q_head)
    for pad in (False, True):
        print(json.dumps({"pad_heads": pad, "pos_per_s": round(bench(cfg, pad))}), flush=True)
