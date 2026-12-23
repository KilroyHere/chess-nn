"""Training-free recirculation (Mozer et al., Google DeepMind, arXiv:2608.17981) on a one-pass chess model.

    PYTHONPATH=. python tools/recirc.py weights/n9_full_ema experiments/recirc/recirc_n9

The stack runs twice on the same position. On the second pass, the residual stream entering layer d gets
alpha * f(z_s) added, where z_s is the first pass's residual after layer s (s > d) and f rescales it, per
square, to the norm of the residual it is added to (the paper's Eq. 1-2 with beta = 1). No weights change.

Selection and reporting are split (rules in experiments/recirc/DESIGN.md):
  1. sweep (s, d, alpha) on 2,000 rows of the validation 'dev' split (tools/hooked.splits) and on the 'dev'
     half of the puzzles (first move, experiments/interp/mistakes_n9_puzzles.csv);
  2. report the best three settings, the one-pass baseline and a control (feedback from a different
     position: same perturbation size, wrong content) on the 10,000-row 'test' split and the 'test' puzzles,
     with the puzzles split into motifs visible on the board vs needing a consequence.
"""

import csv
import json
import sys

import chess
import numpy as np
import torch

from pawn.board import encode_fen
from tools.hooked import Hooked, Val, score, splits

torch.set_grad_enabled(False)
src, out = sys.argv[1], sys.argv[2]
hk = Hooked(src)
L = hk.L
VIS = {"hangingPiece", "mateIn1", "capturingDefender", "trappedPiece"}
CON = {"defensiveMove", "quietMove", "zugzwang", "intermezzo", "deflection", "attraction", "clearance", "interference", "xRayAttack"}


def renorm(z_s, z_d):
    """Rescale z_s per square to the L2 norm of z_d (the paper's f)."""
    return z_s * (z_d.norm(dim=-1, keepdim=True) / z_s.norm(dim=-1, keepdim=True).clamp_min(1e-6))


def policy(boards, aux, cfg=None, shuffle=False, bs=500):
    """Policy logits; cfg = (s, d, alpha) with 1-based layers: source = output of layer s, destination = input
    of layer d. shuffle: feed back the source state of a different position in the batch (control)."""
    outs = []
    for i in range(0, len(boards), bs):
        b, a = boards[i:i + bs], aux[i:i + bs]
        if cfg is None:
            outs.append(hk.run(b, a).pol)
            continue
        s, d, alpha = cfg
        z = hk.run(b, a, keep=("resid",)).resid[(s - 1, "post")]
        if shuffle:
            z = z.roll(1, dims=0)
        outs.append(hk.run(b, a, resid_patch={(d - 1, "pre"): lambda x, z=z: x + alpha * renorm(z, x)}).pol)
    return torch.cat(outs)


# ---------- data
val = Val()
sp = splits(len(val))
dev_rows, test_rows = sp["dev"][:2000], sp["test"]
puz = {"dev": [], "test": []}
for r in csv.DictReader(open("experiments/interp/mistakes_n9_puzzles.csv")):
    b = chess.Board(r["fen"])
    enc = encode_fen(r["fen"])
    flip = enc[3]
    def ix(mv):
        f, t = mv.from_square, mv.to_square
        if flip:
            f, t = f ^ 56, t ^ 56
        return f * 64 + t
    legal = [ix(m) for m in b.legal_moves if not m.promotion or m.promotion == chess.QUEEN]
    th = set(r["themes"].split())
    kind = "visible" if th & VIS and not th & CON else "consequence" if th & CON and not th & VIS else "other"
    puz[r["split"]].append((enc[0], (enc[1], enc[2]), legal, ix(chess.Move.from_uci(r["solution_first_move"][:4])), kind))


def puzzle_tensors(items):
    boards = torch.tensor(np.stack([x[0] for x in items]).astype(np.int64))
    aux = torch.tensor(np.array([x[1] for x in items], dtype=np.int64))
    mask = torch.zeros(len(items), 4096, dtype=torch.bool)
    for r, x in enumerate(items):
        mask[r, x[2]] = True
    sol = torch.tensor([x[3] for x in items])
    kinds = np.array([x[4] for x in items])
    return boards, aux, mask, sol, kinds


P = {k: puzzle_tensors(v) for k, v in puz.items()}


def puzzle_score(pol, split):
    _, _, mask, sol, kinds = P[split]
    ok = (pol.masked_fill(~mask, float("-inf")).argmax(1) == sol).numpy()
    return {"all": float(ok.mean()), "visible": float(ok[kinds == "visible"].mean()), "consequence": float(ok[kinds == "consequence"].mean())}


def evaluate(rows, split, cfg=None, shuffle=False, puzzles=True):
    b, a = val.tensors(rows)
    mask, tgt = val.masks(rows)
    ag, ce = score(policy(b, a, cfg, shuffle), mask, tgt)
    r = {"agree": ag, "ce": ce}
    if puzzles:
        pb, pa = P[split][0], P[split][1]
        r["puzzles"] = puzzle_score(policy(pb, pa, cfg, shuffle), split)
    return r


# ---------- 1. sweep on dev
results = {"model": src, "baseline_dev": evaluate(dev_rows, "dev"), "sweep": []}
base = results["baseline_dev"]
print(f"baseline dev: agree {base['agree']:.2%} ce {base['ce']:.4f} puzzles {base['puzzles']['all']:.2%}", flush=True)
for s in [7, 9, 11, 12, L]:
    for d in [2, 3, 4, 5, 7]:
        if d >= s:
            continue
        for alpha in [0.05, 0.1, 0.2, 0.3]:
            r = evaluate(dev_rows, "dev", (s, d, alpha), puzzles=False)
            r.update(s=s, d=d, alpha=alpha)
            results["sweep"].append(r)
            print(f"s={s:2d} d={d} a={alpha:.2f}: agree {r['agree'] - base['agree']:+.2%} ce {r['ce'] - base['ce']:+.4f}", flush=True)

# dev puzzles for the 8 settings with the best dev agreement (the sweep scores agreement only, for speed)
for r in sorted(results["sweep"], key=lambda r: -r["agree"])[:8]:
    pb, pa = P["dev"][0], P["dev"][1]
    r["puzzles"] = puzzle_score(policy(pb, pa, (r["s"], r["d"], r["alpha"])), "dev")
    print(f"dev puzzles s={r['s']} d={r['d']} a={r['alpha']}: {r['puzzles']['all'] - base['puzzles']['all']:+.2%}", flush=True)

# ---------- 2. best three on test (ranked on dev by agreement + puzzles), with baseline and control
rank = sorted([r for r in results["sweep"] if "puzzles" in r],
              key=lambda r: -(r["agree"] - base["agree"] + r["puzzles"]["all"] - base["puzzles"]["all"]))
results["baseline_test"] = evaluate(test_rows, "test")
results["test"] = []
for r in rank[:3]:
    cfg = (r["s"], r["d"], r["alpha"])
    t = evaluate(test_rows, "test", cfg)
    c = evaluate(test_rows, "test", cfg, shuffle=True)
    results["test"].append({"cfg": cfg, "test": t, "control_wrong_position": c})
    bt = results["baseline_test"]
    print(f"TEST s={cfg[0]} d={cfg[1]} a={cfg[2]}: agree {t['agree'] - bt['agree']:+.2%} (control {c['agree'] - bt['agree']:+.2%}) "
          f"puzzles {t['puzzles']['all'] - bt['puzzles']['all']:+.2%} consequence {t['puzzles']['consequence'] - bt['puzzles']['consequence']:+.2%}", flush=True)
json.dump(results, open(out + ".json", "w"), indent=1)
print("wrote", out + ".json")
