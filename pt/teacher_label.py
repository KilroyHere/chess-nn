"""Precompute a distillation teacher's policy for training shards, so students train at full speed.

    python -m pt.teacher_label <teacher path without .safetensors> --out data/lichess_t data/lichess/train_000.npz ...

For each input shard writes <out>/<same name>.npz holding one array, "tprobs" (N, K_LEGAL) float16: the
teacher's softmax over that position's stored legal-move slots (0 for empty slots), aligned row for row
with the shard. pt.train picks the file up with --teacher-dir and mixes it into the policy target with
--kd-weight, exactly as the online --teacher option does.
"""

import argparse
import os
import time

import numpy as np
import torch

from pt.model import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("teacher")
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--temp", type=float, default=1.0)
    args = ap.parse_args()

    import pt.model as pm

    pm.PAD_HEADS = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    model = load(args.teacher, dev)
    fwd = torch.compile(model) if dev.type == "cuda" else model
    os.makedirs(args.out, exist_ok=True)
    for path in args.shards:
        dst = os.path.join(args.out, os.path.basename(path))
        if os.path.exists(dst):
            continue
        t0 = time.time()
        with np.load(path) as z:
            boards, aux, moves = z["boards"], z["aux"], z["moves"]
        n = len(boards)
        out = np.zeros(moves.shape, np.float16)
        with torch.no_grad():
            for i in range(0, n, args.batch):
                b = torch.from_numpy(boards[i : i + args.batch].astype(np.int64)).to(dev)
                a = torch.from_numpy(aux[i : i + args.batch].astype(np.int64)).to(dev)
                m = torch.from_numpy(moves[i : i + args.batch].astype(np.int64)).to(dev)
                valid = m != 65535
                lg = torch.gather(fwd(b, a)[0].float(), 1, m.masked_fill(~valid, 0)).masked_fill(~valid, -1e9) / args.temp
                out[i : i + args.batch] = torch.softmax(lg, -1).masked_fill(~valid, 0).half().cpu().numpy()
        tmp = dst + ".tmp.npz"
        np.savez_compressed(tmp, tprobs=out)
        os.replace(tmp, dst)
        print(f"{dst}: {n:,} positions, {n / (time.time() - t0):.0f} pos/s", flush=True)


if __name__ == "__main__":
    main()
