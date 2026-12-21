"""A4 add-on: are the two own-queen heads (L13.5, L11.7) redundant? Ablate each and both on positions where
the side to move's single queen is attacked (from the first 6,000 'test' rows) and on matched safe-queen rows.

    PYTHONPATH=. python tools/queen_redundancy.py weights/n9_full_ema experiments/interp/queen_redundancy_n9
"""
import json, sys
import torch
from pt.relations import relations
from tools.hooked import Hooked, Val, splits, score
torch.set_num_threads(4)
src, out = sys.argv[1:3]
hk = Hooked(src); val = Val(); rows = splits(len(val))["test"][:6000]
b, a = val.tensors(rows)
rel = relations(b); opp = b >= 7
att = (rel[:, 8] & opp[:, :, None]).any(1)
one = (b == 5).sum(1) == 1
qsq = (b == 5).float().argmax(1)
qatt = one & att[torch.arange(len(rows)), qsq]
safe = one & ~qatt
means = hk.head_means(*val.tensors(splits(len(val))["dev"][:1000]))
res = {"model": src}
for name, m in [("queen attacked", qatt), ("queen present, safe (first 600)", safe.nonzero().flatten()[:600])]:
    idx = m.nonzero().flatten() if m.dtype == torch.bool else m
    r = rows[idx.numpy()]
    bb, aa = val.tensors(r); mask, tgt = val.masks(r)
    p0, _ = hk.batched(bb, aa)
    lp0 = torch.log_softmax(p0.masked_fill(~mask, float("-inf")), -1)
    qmove = torch.zeros_like(mask)
    for k, i in enumerate(r):
        lg = torch.tensor(val.legal(i)); qmove[k, lg[bb[k, lg // 64] == 5]] = True
    d = {"n": len(r), "intact": {"agreement": score(p0, mask, tgt)[0], "mass on queen moves": float((lp0.exp() * qmove).sum(1).mean())}}
    for lab, hp in [("L13.5", {(12, 4): means[(12, 4)]}), ("L11.7", {(10, 6): means[(10, 6)]}), ("both", {(12, 4): means[(12, 4)], (10, 6): means[(10, 6)]})]:
        p1, _ = hk.batched(bb, aa, head_patch=hp)
        lp1 = torch.log_softmax(p1.masked_fill(~mask, float("-inf")), -1)
        d[lab + " ablated"] = {"agreement": score(p1, mask, tgt)[0], "kl": float((lp0.exp() * (lp0 - lp1).masked_fill(~mask, 0)).sum(1).mean()),
                               "mass on queen moves": float((lp1.exp() * qmove).sum(1).mean()), "top move changes": float((lp1.argmax(1) != lp0.argmax(1)).float().mean())}
    res[name] = d
    print(name, json.dumps(d), flush=True)
json.dump(res, open(out + ".json", "w"), indent=1)
