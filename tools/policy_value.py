"""The policy and value heads: what they read and how they decide (CPU).

    PYTHONPATH=. python tools/policy_value.py weights/n9_full_ema experiments/interp/heads_n9

On fixed 'test' rows (tools/hooked.py):
  policy
    legality         softmax over all 4,096 from-to slots without the legal mask: mass on legal moves
    from x to        per position, the legal-move logits fitted by an additive model a(from) + b(to); R^2 of
                     that fit: how much of the choice is "which piece moves" + "where to" and how much is the
                     interaction the bilinear form adds
    rank             principal components of the 32-dim query (from-side) and key (to-side) vectors over
                     occupied / all squares: how many directions carry 90% of the variance
    last layer       exact effect of each last-layer head (real output vs mean): change in the top move's
                     logit minus the mean legal logit, in the top-1 vs top-2 margin, and in policy entropy
  value
    agreement        value head (expected score) vs the file's Stockfish value (Lichess cloud): Pearson r, mean
                     absolute error, calibration in 10 bins
    piece values     remove one piece (not a king) at a time from 300 positions and record the change in the
                     value head's expected score for the side to move, by piece type, own vs opponent, and
                     opening/middlegame vs endgame (the network's own piece values)
    squares          gradient x input of the value logit at the final-normed square vectors (zero baseline), per square,
                     grouped by the piece on the square (and own pawns by rank)
"""

import json
import sys

import chess
import numpy as np
import torch

from pawn.board import encode_fen
from tools.hooked import PIECE_VAL, Hooked, Val, board_of, splits

torch.set_num_threads(4)
src, out = sys.argv[1], sys.argv[2]
hk = Hooked(src)
L, H = hk.L, hk.H
val = Val()
TEST = splits(len(val))["test"]
BS = 100
log = lambda *a: print(*a, flush=True)
res = {"model": src}
N = 1000
rows = TEST[:N]
b_all, a_all = val.tensors(rows)
mask, _ = val.masks(rows)

with torch.no_grad():
    o_all = []
    for i in range(0, N, BS):
        o_all.append(hk.run(b_all[i:i + BS], a_all[i:i + BS], keep=("resid", "heads")))
    pol = torch.cat([o.pol for o in o_all])
    vlog = torch.cat([o.val for o in o_all])
    xf = torch.cat([o.resid[(L - 1, "post")] for o in o_all])
    h_last = torch.cat([o.heads[L - 1] for o in o_all])  # (N, H, 64, HD)

# ---- legality
pall = torch.softmax(pol, -1)
res["policy_mass_on_legal_moves_unmasked"] = {"mean": float((pall * mask).sum(1).mean()), "min": float((pall * mask).sum(1).min())}
log("legal mass", res["policy_mass_on_legal_moves_unmasked"])

# ---- additive from + to fit on legal moves
r2 = []
for k in range(N):
    lg = torch.tensor(val.legal(rows[k]))
    y = pol[k, lg].double()
    fr, to = lg // 64, lg % 64
    uf, fi = torch.unique(fr, return_inverse=True)
    ut, ti = torch.unique(to, return_inverse=True)
    X = torch.cat([torch.nn.functional.one_hot(fi, len(uf)), torch.nn.functional.one_hot(ti, len(ut))], 1).double()
    if len(y) < 3:
        continue
    w = torch.linalg.lstsq(X, y[:, None]).solution
    resid_ = y - (X @ w)[:, 0]
    r2.append(float(1 - resid_.var() / y.var()) if y.var() > 0 else 1.0)
res["additive_from_plus_to_R2"] = {"mean": float(np.mean(r2)), "median": float(np.median(r2))}
# does the additive fit pick the same top move?
log("additive R2", res["additive_from_plus_to_R2"])

# ---- rank of query/key vectors
with torch.no_grad():
    xn = hk.m.norm(xf)
    qv, kv = hk.m.pq(xn), hk.m.pk(xn)
occ = (b_all > 0)


def ncomp(X, frac=0.9):
    X = X - X.mean(0)
    s = torch.linalg.svdvals(X.double()) ** 2
    c = torch.cumsum(s, 0) / s.sum()
    return int((c < frac).sum()) + 1


res["policy_rank"] = {"query (from-side) on own pieces, 90% var": ncomp(qv[(b_all >= 1) & (b_all <= 6)]),
                      "key (to-side) on all squares, 90% var": ncomp(kv.reshape(-1, kv.shape[-1])),
                      "dimension": int(qv.shape[-1])}
log("rank", res["policy_rank"])

# ---- exact last-layer head effects
mean_last = h_last.mean((0, 2))  # (H, HD)
lp0 = torch.log_softmax(pol.masked_fill(~mask, float("-inf")), -1)
top = lp0.argmax(1)


def stats(p):
    lp = torch.log_softmax(p.masked_fill(~mask, float("-inf")), -1)
    srt = lp.topk(2, -1).values
    rel_top = p.gather(1, top[:, None])[:, 0] - (p * mask).sum(1) / mask.sum(1)
    ent = -(lp.exp() * lp.masked_fill(~mask, 0)).sum(1)
    return rel_top, srt[:, 0] - srt[:, 1], ent


s0 = stats(pol)
last = {}
for h in range(H):
    p1, _ = hk.batched(b_all, a_all, bs=BS, head_patch={(L - 1, h): mean_last[h]})
    s1 = stats(p1)
    # positive = the real head output raises it
    ok = torch.isfinite(s0[1]) & torch.isfinite(s1[1])  # positions with a single legal move have no margin
    last[f"L{L}.{h + 1}"] = {"top move logit vs mean legal": float((s0[0] - s1[0]).mean()), "top1-top2 margin": float((s0[1] - s1[1])[ok].mean()),
                             "policy entropy": float((s0[2] - s1[2]).mean())}
res["last_layer_exact"] = last
log("last layer", last)

# ---- value agreement
ev = torch.sigmoid(vlog).numpy()
sfv = val.value[rows]
res["value_vs_stockfish"] = {"pearson": float(np.corrcoef(ev, sfv)[0, 1]), "mae": float(np.abs(ev - sfv).mean()),
                             "calibration": [{"bin": f"{lo:.1f}-{lo + 0.1:.1f}", "n": int(((ev >= lo) & (ev < lo + 0.1)).sum()),
                                              "network": float(ev[(ev >= lo) & (ev < lo + 0.1)].mean()) if ((ev >= lo) & (ev < lo + 0.1)).any() else None,
                                              "stockfish": float(sfv[(ev >= lo) & (ev < lo + 0.1)].mean()) if ((ev >= lo) & (ev < lo + 0.1)).any() else None}
                                             for lo in np.arange(0, 1.0, 0.1)]}
log("value", {k: v for k, v in res["value_vs_stockfish"].items() if k != "calibration"})

# ---- piece values by deletion
pv = {}
for k in range(300):
    i = rows[k]
    bd = board_of(val.boards[i], val.aux[i])
    base_b, base_a = val.tensors([i])
    heavy = sum(abs(float(PIECE_VAL[p])) for p in val.boards[i] if p not in (0, 1, 6, 7, 12))
    phase = "endgame" if heavy <= 13 else "opening/middlegame"
    edits, meta = [], []
    for sq, pc in bd.piece_map().items():
        if pc.piece_type == chess.KING:
            continue
        e = bd.copy(stack=False)
        e.remove_piece_at(sq)
        if not e.is_valid():
            continue
        edits.append(e)
        meta.append(("own " if pc.color == chess.WHITE else "opponent ") + chess.piece_name(pc.piece_type))
    if not edits:
        continue
    enc = [encode_fen(e.fen()) for e in edits]
    bb = torch.tensor(np.stack([x[0] for x in enc]).astype(np.int64))
    aa = torch.tensor(np.array([(x[1], x[2]) for x in enc], dtype=np.int64))
    with torch.no_grad():
        l0 = float(hk.run(base_b, base_a).val[0])
        l1 = hk.batched(bb, aa, bs=BS)[1]
    for m_, v in zip(meta, l1.tolist()):
        # drop in expected score, and in its logit (the logit does not saturate near won/lost positions)
        pv.setdefault((m_, phase), []).append((1 / (1 + np.exp(-l0)) - 1 / (1 + np.exp(-v)), l0 - v))
res["piece_values_by_deletion"] = {f"{m_} ({ph})": {"mean drop in expected score": float(np.mean([x[0] for x in v])),
                                                     "median drop in value logit": float(np.median([x[1] for x in v])), "n": len(v)} for (m_, ph), v in sorted(pv.items())}
log("piece values", res["piece_values_by_deletion"])

# ---- per-square gradient x input of the value logit
# The final RMSNorm makes the value scale-invariant in the raw residual (x . grad = 0 by Euler's theorem), so
# attribute on the normed square vectors, relative to a zero baseline.
with torch.no_grad():
    xn0 = hk.m.norm(xf[:300])
xg = xn0.clone().requires_grad_(True)
hk.value_from_normed(xg).sum().backward()
gi = (xg.grad * xn0).sum(-1)  # (300, 64)
names = ["empty"] + [f"own {p}" for p in "PNBRQK"] + [f"opponent {p}" for p in "PNBRQK"]
bb = b_all[:300]
sq_attr = {names[p]: {"mean": float(gi[bb == p].mean()), "mean |.|": float(gi[bb == p].abs().mean())} for p in range(13) if (bb == p).any()}
rank = torch.arange(64)[None].expand(300, -1) // 8
for rk in range(1, 7):
    m_ = (bb == 1) & (rank == rk)
    if m_.any():
        sq_attr[f"own pawn on rank {rk + 1}"] = {"mean": float(gi[m_].mean()), "mean |.|": float(gi[m_].abs().mean())}
    m_ = (bb == 7) & (rank == rk)
    if m_.any():
        sq_attr[f"opponent pawn on rank {rk + 1} (side-to-move frame)"] = {"mean": float(gi[m_].mean()), "mean |.|": float(gi[m_].abs().mean())}
res["value_gradient_x_input_by_square_content"] = sq_attr
log("value attribution", sq_attr)
json.dump(res, open(out + ".json", "w"), indent=1)
log("wrote", out + ".json")
