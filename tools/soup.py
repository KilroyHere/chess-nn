"""Weight averaging (model soup) of checkpoints that share an architecture, then a quick local check.

    PYTHONPATH=. python tools/soup.py out_name model_a model_b [model_c ...] [--weights 0.5 0.5] [--check N]

Writes data/models/<out_name>.safetensors/.json. With --check N, prints Lichess val policy/value loss
(first --val-n positions of data/lichess/val.npz) and the accuracy on the first N puzzles for each input and the
soup, so a game test is spent only when the soup beats its best parent.
"""
import argparse, json, shutil

import torch

from pt.model import load, save


ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("models", nargs="+")
ap.add_argument("--weights", type=float, nargs="*")
ap.add_argument("--check", type=int, default=0)
ap.add_argument("--val-n", type=int, default=20000, help="val positions used by --check (CPU: ~20K/min/model)")
a = ap.parse_args()
w = a.weights or [1 / len(a.models)] * len(a.models)
assert len(w) == len(a.models) and abs(sum(w) - 1) < 1e-6
cfgs = [json.load(open(m + ".json")) for m in a.models]
assert all(c == cfgs[0] for c in cfgs), "architectures differ"
ms = [load(m, "cpu") for m in a.models]
soup = load(a.models[0], "cpu")
sd = {k: sum(wi * m.state_dict()[k].float() for wi, m in zip(w, ms)) for k in soup.state_dict()}
soup.load_state_dict(sd)
out = "data/models/" + a.out
save(soup, out)
shutil.copy(a.models[0] + ".json", out + ".json")
print("wrote", out, "weights", w)

if a.check:
    from pt.engine import Engine, puzzle_accuracy
    from pt.train import batch, load_shards, losses

    val = load_shards(["data/lichess/val.npz"], torch.device("cpu"))
    nv = min(a.val_n, len(val["value"]))
    for name, m in list(zip(a.models, ms)) + [(out, soup)]:
        m.eval()
        torch.set_num_threads(max(torch.get_num_threads(), 1))
        tot = torch.zeros(2)
        with torch.no_grad():
            for i in range(0, nv, 2048):
                idx = torch.arange(i, min(i + 2048, nv))
                r = losses(m, *batch(val, idx))
                tot += torch.tensor([float(r[0]), float(r[1])]) * len(idx)
        pol, vl = (tot / nv).tolist()
        pz = puzzle_accuracy(Engine(m), limit=a.check)[0]
        print(f"{name:40s} val pol {pol:.4f} value {vl:.4f}  puzzles {pz:.4f}", flush=True)
