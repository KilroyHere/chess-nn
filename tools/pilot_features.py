"""Pilot, unknown targets: the five layer-8 sparse features with the largest causal effect on the policy that no simple label explains. CPU, ~1 min.

    PYTHONPATH=. python tools/pilot_features.py experiments/interp/pilot_items_unknown.jsonl experiments/interp/pilot_features.json

Eligible: best simple label AUC < 0.9 (A8) and active on 0.5-20% of squares. A gradient screen over all of them keeps 60, then each is
really ablated (its decoder contribution removed on all squares) on 200 test positions; ranked by mean KL from the intact policy.
"""
import json, sys
import numpy as np, torch
from tools.hooked import Hooked, Val, board_of, splits
import chess
torch.set_num_threads(4); hk = Hooked("weights/n9_full_ema"); val = Val(); S = splits(len(val)); rng = np.random.default_rng(22); Z = torch.load("experiments/interp/sae/L8.pt", weights_only=False)
W, be, dec, bd, mu, sd = (Z[k].float() for k in ("enc_w", "enc_b", "dec", "b_dec", "mu", "sd")); lab = {int(k): v for k, v in json.load(open("experiments/interp/sae/L8_top.json"))["best_label"].items()}
def codes(x):
    z = torch.relu(((x - mu) / sd - bd) @ W.T + be); v, i = z.topk(Z["k"], -1); return torch.zeros_like(z).scatter_(-1, i, v)
rows = rng.permutation(S["test"]); P = (7, "post"); scr = rows[:200]; b, a = val.tensors(scr); mask, _ = val.masks(scr); lp = lambda p: torch.log_softmax(p.masked_fill(~mask, float("-inf")), -1)
# screen: |code * gradient of the top move's log-probability along the feature|, summed over squares
cap = {}
def grab(x): cap["x"] = x.detach().requires_grad_(True); return cap["x"]
top = None; q = lp(hk.run(b, a, resid_patch={P: grab}).pol); top = q.argmax(1); q[torch.arange(200), top].sum().backward(); g = cap["x"].grad; x0 = cap["x"].detach(); torch.set_grad_enabled(False)
C = codes(x0); dirs = dec * sd; eff = (C * (g @ dirs.T)).sum(1).abs().mean(0); dens = (C > 0).float().mean((0, 1)); ok = [f for f in range(len(dens)) if f in lab and lab[f][1] < .9 and .005 <= dens[f] <= .20]
short = sorted(ok, key=lambda f: -float(eff[f]))[:60]; base = lp(hk.run(b, a).pol); kl = {}
for f in short:
    y = lp(hk.run(b, a, resid_patch={P: lambda x, f=f: x - C[..., f:f+1] * dirs[f]}).pol); kl[f] = float((base.exp() * (base - y).masked_fill(~mask, 0)).sum(1).mean())
pick = sorted(short, key=lambda f: -kl[f])[:5]; info = [{"target": f"U{n+1}", "feature": f, "mean KL when removed": round(kl[f], 4), "active on": round(float(dens[f]), 4), "best simple label": lab[f]} for n, f in enumerate(pick)]
r2 = rows[200:1700]; X = []
for i in range(0, len(r2), 250):
    b, a = val.tensors(r2[i:i+250]); X.append(codes(hk.run(b, a, keep=("resid",)).resid[P])[..., pick])
X = torch.cat(X).numpy(); I = []; B = val.boards[r2]
for n, f in enumerate(pick):  # 60 active squares (at most one per board), 30 silent ones holding the same kinds of piece, 30 silent ones at random
    on = {}; [on.setdefault(int(r), int(s)) for r, s in rng.permutation(np.argwhere(X[..., n] > 0))]; act = list(on.items())[:60]; used = {r for r, _ in act}; off = np.argwhere(X[..., n] == 0); off = off[rng.permutation(len(off))]; c = list(act)
    want = [int(B[r, s]) for r, s in act[:30]]; pool = {}; [pool.setdefault(int(B[r, s]), []).append((int(r), int(s))) for r, s in off[:20000] if int(r) not in used]
    for w in want:
        if pool.get(w): c.append(pool[w].pop())
    c += [(int(r), int(s)) for r, s in off[20000:20000 + 120 - len(c)]]
    for r, s in c: I.append({"target": f"U{n+1}", "fen": board_of(B[r], val.aux[r2[r]]).fen(), "square": chess.square_name(s), "value": round(float(X[r, s, n]), 4)})
open(sys.argv[1], "w").write("".join(json.dumps(x) + "\n" for x in I)); json.dump({"eligible": len(ok), "picked": info}, open(sys.argv[2], "w"), indent=1); print(len(ok), *info, sep="\n")
