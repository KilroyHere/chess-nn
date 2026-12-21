"""Interpretability study of a checkpoint (CPU; about 30-60 minutes for the 9M model).

    PYTHONPATH=. python tools/interp_study.py weights/n9_full_ema data/lichess/val.npz experiments/interp/study_n9

Positions are a fixed random sample of the validation file (Lichess positions with Stockfish's move
distribution). Parts, each written to <out>.json and summarised in <out>.md:
  1. ablations   mean-ablate each attention head (its output replaced by its average over the sample) and
                 measure agreement with Stockfish's best move and cross-entropy to Stockfish's moves;
                 also remove the position table or the relation input from every layer.
  2. probes      linear probes on the residual stream after every layer, per square (piece, attacked by
                 the opponent, defended, best move's from- and to-square) and per position (in check,
                 material balance), trained on 80% of positions and scored on the other 20%.
  3. tuned lens  a learned affine map per layer onto the last layer's residual, next to the logit lens:
                 how often each layer's top move is a capture, and agreement with Stockfish and the final
                 move. Tells a real early preference for captures from an artefact of the logit lens.
  4. heads       for every head in the last layer: attention by the kind of piece on the key square
                 (against its share of squares), the own-queen test for head 5 (queen square vs d1), and
                 attention to the piece's own legal destinations.
"""

import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

from pt.model import REL_IDX, load
from pt.relations import relations

torch.manual_seed(0)
src, data, out = sys.argv[1:4]
N_ABL, N_PROBE, N_LENS = 2000, 1500, 2000
m = load(src).eval()
for p_ in m.parameters():
    p_.requires_grad_(False)
c = m.cfg
LAYERS, H = c.layers, c.heads
D = c.dim
HD = D // H

raw = np.load(data)
rng = np.random.default_rng(0)
idx = rng.choice(len(raw["value"]), size=max(N_ABL, N_PROBE + 0, N_LENS) + 500, replace=False)
BOARDS = torch.tensor(raw["boards"][idx].astype(np.int64))
AUX = torch.tensor(raw["aux"][idx].astype(np.int64))
MOVES = raw["moves"][idx].astype(np.int64)
PROBS = raw["probs"][idx].astype(np.float32)
GEOM = (m.g_orth, m.g_diag, m.g_knight, m.g_king, m.g_pup, m.g_pdown, m.g_between)
PIECE_VAL = torch.tensor([0, 1, 3, 3, 5, 9, 0, -1, -3, -3, -5, -9, 0], dtype=torch.float32)  # own - opponent


def legal_of(i):
    mv = MOVES[i]
    return mv[mv < 4096]


def forward(boards, aux, ablate=None, mean_out=None, no_pos=False, no_rel=False, keep=False):
    """The forward pass block by block (pt/model.py). ablate: (layer, head) whose output becomes mean_out.
    keep: also return residuals after the embedding and every layer, and every layer's attention.
    -> policy logits (B, 4096) [, residuals list, attentions list, head outputs per layer]"""
    B = boards.shape[0]
    x = m.piece(boards) + m.square
    x = x + (m.castle(aux[:, 0]) + m.ep(aux[:, 1]))[:, None]
    rel = relations(boards, GEOM).float()
    res, atts, heads = [x], [], []
    for li, b in enumerate(m.blocks):
        y = b.n1(x)
        q, k, v = b.qkv(y).reshape(B, 64, 3, H, HD).permute(2, 0, 3, 1, 4)
        q, k = b.qn(q), b.kn(k)
        s = q @ k.transpose(-1, -2) * HD**-0.5
        if b.rel is not None and not no_pos:
            s = s + b.rel.reshape(H, 225)[:, REL_IDX].reshape(1, H, 64, 64)
        if b.rk is not None and not no_rel:
            s = s + b.rel_graph_bias(q, rel)
        p = torch.softmax(s, -1)
        a = p @ v  # (B, H, 64, HD)
        if ablate is not None and ablate[0] == li:
            a = a.clone()
            a[:, ablate[1]] = mean_out[li][ablate[1]]
        if keep:
            atts.append(p)
            heads.append(a.mean((0, 2)))  # mean output per head: (H, HD)
        x = x + b.proj(a.transpose(1, 2).reshape(B, 64, D))
        g, u = b.up(b.n2(x)).chunk(2, dim=-1)
        x = x + b.down(F.silu(g) * u)
        if keep:
            res.append(x)
    pol = policy(x)
    return (pol, res, atts, heads) if keep else pol


def policy(x):
    xn = m.norm(x)
    return (m.pq(xn) @ m.pk(xn).transpose(1, 2) * c.policy_dim**-0.5).reshape(x.shape[0], -1)


def targets(rows):
    """Legal-move mask, Stockfish's move distribution and best move as (len(rows), 4096) tensors."""
    mask = torch.zeros(len(rows), 4096, dtype=torch.bool)
    tgt = torch.zeros(len(rows), 4096)
    for r, i in enumerate(rows):
        legal = legal_of(i)
        mask[r, legal] = True
        pr = torch.tensor(PROBS[i][: len(legal)])
        tgt[r, legal] = pr / pr.sum()
    return mask, tgt, tgt.argmax(1)


TG = None


def score(pol, rows):
    """Agreement with Stockfish's best move and cross-entropy to Stockfish's move distribution."""
    mask, tgt, best = TG
    lp = torch.log_softmax(pol.masked_fill(~mask, float("-inf")), -1)
    agree = float((lp.argmax(1) == best).float().mean())
    ce = float(-(tgt * lp.masked_fill(~mask, 0)).sum(1).mean())
    return agree, ce


def batched(fn, rows, bs=250):
    outs = [fn(BOARDS[rows[i:i + bs]], AUX[rows[i:i + bs]]) for i in range(0, len(rows), bs)]
    return outs


results = {"model": src, "positions": {"ablation": N_ABL, "probes": N_PROBE, "lens": N_LENS}}
log = lambda *a: print(*a, flush=True)

with torch.no_grad():
    # ---------- 1. ablations
    rows = np.arange(N_ABL)
    TG = targets(rows)
    means = None
    acc = [torch.zeros(H, HD) for _ in range(LAYERS)]
    pols = []
    for i in range(0, N_ABL, 250):
        j = min(i + 250, N_ABL)
        pol, _, _, hs = forward(BOARDS[i:j], AUX[i:j], keep=True)
        pols.append(pol)
        for li in range(LAYERS):
            acc[li] += hs[li] * min(250, N_ABL - i) / N_ABL
    means = acc
    base = score(torch.cat(pols), rows)
    log(f"baseline: agreement {base[0]:.1%}, cross-entropy {base[1]:.3f}")
    abl = []
    for li in range(LAYERS):
        for h in range(H):
            pol = torch.cat(batched(lambda b, a: forward(b, a, ablate=(li, h), mean_out=means), rows))
            s = score(pol, rows)
            abl.append({"layer": li + 1, "head": h + 1, "agreement": s[0], "ce": s[1], "d_agreement": s[0] - base[0], "d_ce": s[1] - base[1]})
        log(f"  layer {li + 1}: worst head d_ce {max(x['d_ce'] for x in abl[-H:]):+.3f}")
    bias = {}
    for name, kw in [("no position table", {"no_pos": True}), ("no relation input", {"no_rel": True}), ("neither", {"no_pos": True, "no_rel": True})]:
        s = score(torch.cat(batched(lambda b, a: forward(b, a, **kw), rows)), rows)
        bias[name] = {"agreement": s[0], "ce": s[1]}
        log(f"  {name}: agreement {s[0]:.1%}, ce {s[1]:.3f}")
    results["ablation"] = {"baseline": {"agreement": base[0], "ce": base[1]}, "heads": abl, "biases": bias}

    # ---------- collect residuals and attention for probes, lens and heads
    prow = np.arange(N_PROBE)
    R = [[] for _ in range(LAYERS + 1)]
    ATT_LAST = []
    for i in range(0, N_PROBE, 250):
        j = min(i + 250, N_PROBE)
        _, res, atts, _ = forward(BOARDS[i:j], AUX[i:j], keep=True)
        for li in range(LAYERS + 1):
            R[li].append(res[li])  # float32: the residual stream reaches millions, past float16's range
        ATT_LAST.append(atts[-1])
    R = [torch.cat(r) for r in R]  # each (N, 64, D)
    ATT_LAST = torch.cat(ATT_LAST)  # (N, H, 64, 64)

# ---------- massive activations: a few residual dimensions grow huge
massive = []
for li in range(LAYERS + 1):
    mag = R[li].abs().amax((0, 1))  # largest |value| per dimension, over positions and squares
    med = float(mag.median())
    big = (mag > 100 * med).nonzero().flatten().tolist()
    massive.append({"layer": li, "max_abs": float(R[li].abs().max()), "median_dim_max_abs": med, "dims_over_100x_median": big,
                    "share_of_norm_in_those_dims": float((R[li][..., big] ** 2).sum() / (R[li] ** 2).sum()) if big else 0.0})
results["massive_activations"] = massive
log("massive: " + " | ".join(f"L{x['layer']} max {x['max_abs']:.0f} dims {x['dims_over_100x_median']}" for x in massive))

# ---------- 2. probes
b = BOARDS[:N_PROBE]
rel = relations(b, GEOM)
own = (b >= 1) & (b <= 6)
opp = b >= 7
att = rel[:, 8]  # (N, i, j): the piece on i attacks/defends j
attacked_by_opp = (att & opp[:, :, None]).any(1)  # square j attacked by an opponent piece
defended_by_own = (att & own[:, :, None]).any(1)
best = torch.tensor([MOVES[i][int(np.argmax(PROBS[i]))] for i in range(N_PROBE)])
from_sq = F.one_hot(best // 64, 64).bool()
to_sq = F.one_hot(best % 64, 64).bool()
king = (b == 6)
in_check = (attacked_by_opp & king).any(1)
material = (PIECE_VAL[b]).sum(1)

split = int(0.8 * N_PROBE)


def train_probe(X, y, kind, steps=300, per=1):
    """Linear probe, full batch with Adam. kind: 'bin' (logistic), 'multi' (13 classes) or 'reg'.
    Rows come in groups of `per` per position, in position order: the first 80% of positions train."""
    cut = split * per
    Xtr, Xte = X[:cut].float(), X[cut:].float()
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-5
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    ytr, yte = y[:cut], y[cut:]
    out_dim = 13 if kind == "multi" else 1
    W = torch.zeros(X.shape[1], out_dim, requires_grad=True)
    b0 = torch.zeros(out_dim, requires_grad=True)
    opt = torch.optim.Adam([W, b0], lr=0.05)
    for _ in range(steps):
        z = Xtr @ W + b0
        if kind == "bin":
            loss = F.binary_cross_entropy_with_logits(z[:, 0], ytr.float())
        elif kind == "multi":
            loss = F.cross_entropy(z, ytr)
        else:
            loss = F.mse_loss(z[:, 0], ytr)
        loss = loss + 1e-4 * (W**2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        z = Xte @ W + b0
        if kind == "bin":
            pred = z[:, 0] > 0
            pos, neg = yte.bool(), ~yte.bool()
            return float(0.5 * ((pred & pos).sum() / pos.sum().clamp_min(1) + (~pred & neg).sum() / neg.sum().clamp_min(1)))  # balanced accuracy
        if kind == "multi":
            return float((z.argmax(1) == yte).float().mean())
        return float(1 - ((z[:, 0] - yte) ** 2).mean() / yte.var())  # R^2


per_square = {  # (target (N, 64), kind)
    "piece on the square": (b, "multi"),
    "attacked by the opponent": (attacked_by_opp, "bin"),
    "defended by own pieces": (defended_by_own, "bin"),
    "from-square of Stockfish's move": (from_sq, "bin"),
    "to-square of Stockfish's move": (to_sq, "bin"),
}
probes = {}
sq_sample = torch.randint(0, 64, (N_PROBE, 16))  # 16 squares per position keeps the probe data small
for name, (tgt, kind) in per_square.items():
    probes[name] = []
    for li in range(LAYERS + 1):
        X = torch.gather(R[li], 1, sq_sample[:, :, None].expand(-1, -1, D)).reshape(-1, D)
        y = torch.gather(tgt.long() if kind != "bin" else tgt.long(), 1, sq_sample).reshape(-1)
        # keep the 80/20 split by position: rows are grouped 16 per position in order
        probes[name].append(train_probe(X, y, kind, per=16))
    log(f"probe {name}: " + " ".join(f"{v:.2f}" for v in probes[name]))
for name, (tgt, kind) in {"in check": (in_check, "bin"), "material balance": (material, "reg")}.items():
    probes[name] = []
    for li in range(LAYERS + 1):
        X = R[li].float().mean(1)
        probes[name].append(train_probe(X, tgt.float() if kind == "reg" else tgt, kind))
    log(f"probe {name}: " + " ".join(f"{v:.2f}" for v in probes[name]))
base_rates = {"attacked by the opponent": float(attacked_by_opp.float().mean()), "defended by own pieces": float(defended_by_own.float().mean()), "in check": float(in_check.float().mean())}
results["probes"] = {"scores": probes, "metric": "balanced accuracy (binary), accuracy (piece), R^2 (material)", "base_rates": base_rates, "layers": "0 = embedding, 1..L = after each layer"}

# ---------- 3. tuned lens (trained on probe positions, scored on held-out ones)
with torch.no_grad():
    final_pol_tr = policy(R[-1][:split].float())
lens_maps = []
for li in range(1, LAYERS):
    A = torch.nn.Linear(D, D)
    torch.nn.init.eye_(A.weight)
    torch.nn.init.zeros_(A.bias)
    opt = torch.optim.Adam(A.parameters(), lr=1e-3)
    Xl = R[li][:split].float()
    for step in range(250):
        bi = torch.randint(0, split, (256,))
        lp = torch.log_softmax(policy(A(Xl[bi])), -1)
        tgt = torch.softmax(final_pol_tr[bi], -1)
        loss = F.kl_div(lp, tgt, reduction="batchmean")
        opt.zero_grad()
        loss.backward()
        opt.step()
    lens_maps.append(A)
log("tuned lens trained")
te = np.arange(split, N_PROBE)
cap = lambda i, mv: bool(BOARDS[i, mv % 64] >= 7)
sf_best = {i: MOVES[i][int(np.argmax(PROBS[i]))] for i in te}
lens_rows = []
with torch.no_grad():
    final_top = {}
    pf = policy(R[-1][te].float())
    for r, i in enumerate(te):
        legal = legal_of(i)
        final_top[i] = legal[int(torch.argmax(pf[r, legal]))]
    for li in range(1, LAYERS + 1):
        X = R[li][te].float()
        out_ = {}
        for kind, pol in [("logit", policy(X)), ("tuned", policy(lens_maps[li - 1](X)) if li < LAYERS else policy(X))]:
            tops = [legal_of(i)[int(torch.argmax(pol[r, legal_of(i)]))] for r, i in enumerate(te)]
            out_[kind] = {"capture": float(np.mean([cap(i, t) for i, t in zip(te, tops)])),
                          "agree_stockfish": float(np.mean([t == sf_best[i] for i, t in zip(te, tops)])),
                          "agree_final": float(np.mean([t == final_top[i] for i, t in zip(te, tops)]))}
        lens_rows.append({"layer": li, **out_})
results["lens"] = {"rows": lens_rows, "stockfish_capture_rate": float(np.mean([cap(i, sf_best[i]) for i in te])), "positions": len(te)}
log("lens: " + " | ".join(f"L{r['layer']} logit {r['logit']['capture']:.0%} tuned {r['tuned']['capture']:.0%}" for r in lens_rows))

# ---------- 4. heads in the last layer
A_ = ATT_LAST  # (N, H, 64, 64), side-to-move frame
qmask = own  # queries: the side to move's pieces
kinds = ["empty"] + [f"own {p}" for p in "PNBRQK"] + [f"opponent {p}" for p in "PNBRQK"]
key_kind = F.one_hot(b, 13).float()  # (N, 64 keys, 13)
share = key_kind.mean((0, 1))  # base rate of each kind among squares
heads = []
for h in range(H):
    a = A_[:, h]  # (N, q, k)
    mass = torch.einsum("nqk,nkc->nqc", a, key_kind)[qmask].mean(0)  # attention by key kind, own-piece queries
    lift = (mass / share.clamp_min(1e-6)).tolist()
    top = sorted(range(13), key=lambda k_: -lift[k_])[:3]
    heads.append({"head": h + 1, "mass": dict(zip(kinds, mass.tolist())), "lift": dict(zip(kinds, lift)), "top_by_lift": [kinds[k_] for k_ in top]})
# Head 5 as a queen hub: positions where the own queen exists and is not on d1 (square 3).
qsq = (b == 5).float().argmax(1)
has_q = (b == 5).any(1) & (qsq != 3)
qtest = {}
for h in range(H):
    a = A_[:, h]
    to_q = torch.stack([a[i][own[i]][:, qsq[i]].mean() for i in range(N_PROBE) if has_q[i]]).mean()
    to_d1 = torch.stack([a[i][own[i]][:, 3].mean() for i in range(N_PROBE) if has_q[i]]).mean()
    qtest[h + 1] = {"to_own_queen": float(to_q), "to_d1": float(to_d1), "uniform": 1 / 64}
# Attention to the piece's own legal destinations (from relation channel 8: squares it attacks or defends)
dest = {}
for h in range(H):
    a = A_[:, h]
    on_dest = (a * att.float())[own].sum(-1).mean()
    chance = att.float()[own].sum(-1).mean() / 64
    dest[h + 1] = {"on_own_reach": float(on_dest), "chance": float(chance)}
results["heads_last_layer"] = {"by_key_kind": heads, "queen_test": qtest, "reach_test": dest, "queen_test_positions": int(has_q.sum())}

json.dump(results, open(out + ".json", "w"), indent=1)
log("wrote", out + ".json")
