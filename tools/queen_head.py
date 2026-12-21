"""The queen tracker end to end (last-layer head 5 of the 9M model by default).

    PYTHONPATH=. python tools/queen_head.py weights/n9_full_ema experiments/interp/queen_n9 13 5

Rows: the fixed 'test' split (tools/hooked.py), positions where the side to move has exactly one queen unless
stated. Parts (written to <out>.json):
  attention   share of the head's attention on the own queen's square, from own-piece queries, by query piece;
              by the queen's situation (attacked by the opponent or not; on d1 or not); where it goes when there
              is no own queen (entropy, share on own pieces by kind)
  logit parts the attention logit to the queen's square split into content / position table / relation input,
              against the mean logit to other squares
  key side    recompute the head's attention with the KEY at the queen's square built from substitutes, all
              else (queries, other keys, biases) real: the real residual; the bare embedding of that square
              (piece + square + castling/ep); the residual after layer 1; the mean residual of own non-queen
              pieces in that position; the residual of the queen's square in another test position that also
              has an own queen (same square not required). Share on the queen square under each substitute
              tells which features the head keys on.
  writes      direct effect of the head's output on the policy (exact through the final norm up to its scale):
              mean logit change (head output vs its mean) for legal moves grouped by the moving piece; and for
              moves whose to-square the own queen attacks/defends vs not
  ablation    mean ablation: KL from the unablated policy and agreement with Stockfish, split by Stockfish's
              best move being a queen move or not, by queen present or absent, queen attacked or not
"""

import json
import sys

import numpy as np
import torch

from pt.model import REL_IDX
from pt.relations import relations
from tools.hooked import Hooked, Val, score, splits

torch.set_num_threads(4)
src, out = sys.argv[1], sys.argv[2]
LAYER, HEAD = int(sys.argv[3]) - 1, int(sys.argv[4]) - 1
N, BS = 2000, 100
hk = Hooked(src)
H, D, HD = hk.H, hk.D, hk.HD
blk = hk.m.blocks[LAYER]
val = Val()
test = splits(len(val))["test"][:N]
log = lambda *a: print(*a, flush=True)
res = {"model": src, "head": f"L{LAYER + 1}.{HEAD + 1}"}
PN = "PNBRQK"

with torch.no_grad():
    X_in, X_emb, X_1, ATT, PARTS, HOUT = [], [], [], [], [], []
    for i in range(0, N, BS):
        b, a = val.tensors(test[i:i + BS])
        o = hk.run(b, a, keep=("resid", "attn", "parts", "heads"))
        X_in.append(o.resid[(LAYER - 1, "post")] if LAYER else o.resid["emb"])
        X_emb.append(o.resid["emb"])
        X_1.append(o.resid[(0, "post")])
        ATT.append(o.attn[LAYER][:, HEAD])
        PARTS.append({k: v[:, HEAD].expand(len(b), -1, -1) for k, v in o.parts[LAYER].items()})  # the position table has batch 1
        HOUT.append(o.heads[LAYER][:, HEAD])
    X_in, X_emb, X_1, ATT, HOUT = map(torch.cat, (X_in, X_emb, X_1, ATT, HOUT))
    PARTS = {k: torch.cat([p[k] for p in PARTS]) for k in PARTS[0]}
    B_all, A_all = val.tensors(test)
    REL = relations(B_all)

own = (B_all >= 1) & (B_all <= 6)
nq = (B_all == 5).sum(1)
one_q = nq == 1
qsq = (B_all == 5).float().argmax(1)
att_by_opp = (REL[:, 8] & (B_all >= 7)[:, :, None]).any(1)  # (N, 64) square attacked by an opponent piece
q_att = att_by_opp[torch.arange(N), qsq] & one_q
ar = torch.arange(N)


def share_on_queen(att, rows):
    """mean over rows and own-piece queries of attention on the queen square."""
    vals = [att[i][own[i]][:, qsq[i]].mean() for i in rows]
    return float(torch.stack(vals).mean()) if vals else None


rows1 = one_q.nonzero().flatten().tolist()
attn = {"positions with one own queen": len(rows1), "uniform": 1 / 64,
        "all": share_on_queen(ATT, rows1),
        "queen on d1": share_on_queen(ATT, [i for i in rows1 if qsq[i] == 3]),
        "queen off d1": share_on_queen(ATT, [i for i in rows1 if qsq[i] != 3]),
        "queen attacked by the opponent": share_on_queen(ATT, [i for i in rows1 if q_att[i]]),
        "queen not attacked": share_on_queen(ATT, [i for i in rows1 if not q_att[i]])}
by_q = {}
for p in range(1, 7):
    v = [ATT[i][B_all[i] == p][:, qsq[i]].mean() for i in rows1 if (B_all[i] == p).any() and p != 5]
    if p == 5:
        v = [ATT[i][qsq[i], qsq[i]] for i in rows1]
    by_q["query: own " + PN[p - 1]] = float(torch.stack(v).mean())
attn["by query piece"] = by_q
noq = (nq == 0).nonzero().flatten().tolist()
if noq:
    a0 = ATT[noq]
    o0 = own[noq]
    ent = float((-(a0 * torch.log(a0 + 1e-12)).sum(-1))[o0].mean())
    kinds = {}
    for p in range(13):
        kinds[".PNBRQKpnbrqk"[p] if p else "empty"] = float(((a0 * (B_all[noq] == p).float()[:, None, :]).sum(-1))[o0].mean())
    attn["no own queen"] = {"positions": len(noq), "entropy": ent, "share by key kind (P..K own, p..k opponent)": kinds}
ents = float((-(ATT[rows1] * torch.log(ATT[rows1] + 1e-12)).sum(-1))[own[rows1]].mean())
attn["entropy with a queen"] = ents
res["attention"] = attn
log("attention", attn)

# ---- logit parts to the queen square vs other squares
lp = {}
for k, v in PARTS.items():
    to_q = torch.stack([v[i][own[i]][:, qsq[i]].mean() for i in rows1]).mean()
    other = torch.stack([v[i][own[i]].mean() for i in rows1]).mean()
    lp[k] = {"to queen square": float(to_q), "mean over squares": float(other), "difference": float(to_q - other)}
res["logit_parts"] = lp
log("logit parts", lp)


# ---- key-side substitutes
def head_attn(x, x_key, b):
    """Attention of the head with keys computed from x_key (B,64,D) and queries/biases from x."""
    Bn = x.shape[0]
    y, yk = blk.n1(x), blk.n1(x_key)
    W = blk.qkv.weight
    q = (y @ W[HEAD * HD:(HEAD + 1) * HD].T)
    k = (yk @ W[D + HEAD * HD:D + (HEAD + 1) * HD].T)
    q, k = blk.qn(q), blk.kn(k)
    s = q @ k.transpose(-1, -2) * HD**-0.5
    if blk.rel is not None:
        s = s + blk.rel.reshape(H, 225)[HEAD, REL_IDX].reshape(64, 64)[None]
    if blk.rk is not None:
        rel = relations(b).float()
        qe = q @ blk.rk[HEAD].T  # (B, 64, R)
        s = s + torch.einsum("bir,brij->bij", qe, rel) * HD**-0.5
    return torch.softmax(s, -1)


rng = np.random.default_rng(0)
other_q = rng.permutation(rows1)
subs = {}
with torch.no_grad():
    R = torch.tensor(rows1)
    xb, bb = X_in[R], B_all[R]
    qs = qsq[R]
    check = head_attn(xb, xb, bb)
    subs["real (check: recomputed)"] = share_on_queen_sub = float(torch.stack([check[j][own[r]][:, qs[j]].mean() for j, r in enumerate(rows1)]).mean())

    def sub_share(make):
        xk = xb.clone()
        for j in range(len(rows1)):
            xk[j, qs[j]] = make(j)
        att = head_attn(xb, xk, bb)
        return float(torch.stack([att[j][own[r]][:, qs[j]].mean() for j, r in enumerate(rows1)]).mean())

    subs["bare embedding (piece + square)"] = sub_share(lambda j: X_emb[rows1[j], qs[j]])
    subs["residual after layer 1"] = sub_share(lambda j: X_1[rows1[j], qs[j]])
    subs["mean of own non-queen pieces"] = sub_share(lambda j: X_in[rows1[j]][own[rows1[j]] & (B_all[rows1[j]] != 5)].mean(0))
    subs["queen residual from another position"] = sub_share(lambda j: X_in[other_q[j], qsq[other_q[j]]])
    # Is "the queen is attacked" in the queen's key? Swap keys between attacked and safe queens of other positions.
    att_rows = [r for r in rows1 if q_att[r]]
    safe_rows = [r for r in rows1 if not q_att[r]]
    ra = rng.choice(att_rows, size=len(rows1))
    rs = rng.choice(safe_rows, size=len(rows1))
    is_att = torch.tensor([bool(q_att[r]) for r in rows1])

    def sub_share_split(make):
        xk = xb.clone()
        for j in range(len(rows1)):
            xk[j, qs[j]] = make(j)
        att = head_attn(xb, xk, bb)
        sh = torch.stack([att[j][own[r]][:, qs[j]].mean() for j, r in enumerate(rows1)])
        return {"queen attacked here": float(sh[is_att].mean()), "queen safe here": float(sh[~is_att].mean())}

    subs["by situation: real key"] = sub_share_split(lambda j: xb[j, qs[j]])
    subs["by situation: key of an ATTACKED queen from another position"] = sub_share_split(lambda j: X_in[ra[j], qsq[ra[j]]])
    subs["by situation: key of a SAFE queen from another position"] = sub_share_split(lambda j: X_in[rs[j], qsq[rs[j]]])
    subs["own rook residual from the same position (if any)"] = sub_share(
        lambda j: X_in[rows1[j]][B_all[rows1[j]] == 4][0] if (B_all[rows1[j]] == 4).any() else X_in[rows1[j], qs[j]])
res["key_substitutes"] = subs
log("key substitutes", subs)

# ---- writes: direct policy effect of the head's output vs its mean
mean_out = HOUT.reshape(-1, HD).mean(0)
with torch.no_grad():
    groups = {f"moving piece {p}": [] for p in PN}
    groups.update({"to-square reached by own queen": [], "to-square not reached by own queen": []})
    for i in range(0, N, BS):
        rows = list(range(i, min(i + BS, N)))
        b, a = val.tensors(test[rows])
        o_real = hk.run(b, a)
        o_mean = hk.run(b, a, head_patch={(LAYER, HEAD): mean_out})
        d = o_real.pol - o_mean.pol  # logit change caused by the real output (direct + nothing downstream: last layer)
        for r, i_ in enumerate(rows):
            lg = val.legal(test[i_])
            bd = B_all[i_]
            dd = d[r, lg] - d[r, lg].mean()  # relative to the position's average change
            fr, to = lg // 64, lg % 64
            reach = REL[i_, 8][qsq[i_]] if one_q[i_] else torch.zeros(64, dtype=torch.bool)
            for n_, f_, t_ in zip(dd.tolist(), fr, to):
                groups[f"moving piece {PN[int(bd[f_]) - 1]}"].append(n_)
                if one_q[i_] and int(bd[f_]) != 5:
                    groups["to-square reached by own queen" if bool(reach[t_]) else "to-square not reached by own queen"].append(n_)
    res["writes"] = {k: {"mean relative logit change": float(np.mean(v)), "moves": len(v)} for k, v in groups.items() if v}
log("writes", res["writes"])

# ---- ablation, stratified
mask, tgt = val.masks(test)
best = tgt.argmax(1)
best_piece = B_all[ar, best // 64]
with torch.no_grad():
    p0, _ = hk.batched(B_all, A_all, bs=BS)
    p1, _ = hk.batched(B_all, A_all, bs=BS, head_patch={(LAYER, HEAD): mean_out})
lp0 = torch.log_softmax(p0.masked_fill(~mask, float("-inf")), -1)
lp1 = torch.log_softmax(p1.masked_fill(~mask, float("-inf")), -1)
kl = (lp0.exp() * (lp0 - lp1).masked_fill(~mask, 0)).sum(1)
ag0 = (lp0.argmax(1) == best).float()
ag1 = (lp1.argmax(1) == best).float()
strata = {"all": torch.ones(N, dtype=torch.bool), "best move is a queen move": best_piece == 5, "best move is not a queen move": best_piece != 5,
          "own queen present": nq >= 1, "no own queen": nq == 0, "queen attacked": q_att, "queen present, not attacked": one_q & ~q_att}
abl = {}
for k, m_ in strata.items():
    if m_.any():
        abl[k] = {"positions": int(m_.sum()), "kl": float(kl[m_].mean()), "agreement before": float(ag0[m_].mean()), "agreement after": float(ag1[m_].mean())}
# probability mass on queen moves before/after
qmove = torch.zeros(N, 4096, dtype=torch.bool)
for i in range(N):
    lg = torch.tensor(val.legal(test[i]))
    qmove[i, lg[B_all[i, lg // 64] == 5]] = True
abl["mass on queen moves"] = {"before": float((lp0.exp() * qmove).sum(1)[nq >= 1].mean()), "after": float((lp1.exp() * qmove).sum(1)[nq >= 1].mean())}
res["ablation"] = abl
log("ablation", abl)
json.dump(res, open(out + ".json", "w"), indent=1)
log("wrote", out + ".json")
