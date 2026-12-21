"""The layer-1 core: what layer-1 heads compute, what they write, who reads it, why the rest depends on it.

    PYTHONPATH=. python tools/l1_core.py weights/n9_full_ema experiments/interp/l1core_n9 "7,6"

Heads are 1-based in the argument (layer 1 is implied). Rows: fixed 'test' split for scoring, 'dev' for means
and probes (tools/hooked.py). Parts, written to <out>.json:
  substitutes  replace the head's output with: zero; its mean over positions and squares (mean ablation);
               its mean at that square; its mean given the square and the piece on it ("lookup": all a
               context-free table could know); the same head's output from another position (resample).
               Scored by agreement with Stockfish, cross-entropy, KL from the unablated policy, top-move changes.
               If the lookup substitute recovers the network, the head's output is a function of the local
               square and piece; what is lost beyond it is context.
  norm share   share of the residual stream after layer 1 written by each layer-1 head, and by the embedding
  probes       ridge probes on the residual after layer 1, with the head intact and mean-ablated: piece on
               the square (13-way accuracy, by nearest class mean of a ridge fit), attacked by the opponent,
               defended (AUC)
  readers      (a) weight-based composition scores of the head's write with every later head's query, key and
               value maps and with each MLP's input (Elhage et al. 2021), against random writes of the same
               shape; (b) causal: mean-ablate the head and measure how much each later head's attention
               changes (total variation, own-piece queries)
  where        patch the mean-ablation only on some squares (the top move's from-square, its to-square, the
               other own pieces, opponent pieces, empty squares): which squares need the head's real output
"""

import json
import sys

import numpy as np
import torch

from tools.hooked import Hooked, Val, score, splits

torch.set_num_threads(4)
torch.manual_seed(0)
src, out, hs = sys.argv[1], sys.argv[2], [int(x) - 1 for x in sys.argv[3].split(",")]
N, NP, NR = 1000, 2000, 300
BS = 100
hk = Hooked(src)
L, H, D, HD = hk.L, hk.H, hk.D, hk.HD
val = Val()
sp = splits(len(val))
test, dev = sp["test"][:N], sp["dev"][:NP]
log = lambda *a: print(*a, flush=True)
res = {"model": src, "heads": [f"L1.{h + 1}" for h in hs]}


def outputs(rows, keep=("heads",), **kw):
    acc = []
    with torch.no_grad():
        for i in range(0, len(rows), BS):
            b, a = val.tensors(rows[i:i + BS])
            acc.append(hk.run(b, a, keep=keep, **kw))
    return acc


# ---- means from dev rows: global, per square, per (square, piece)
sum_sq = torch.zeros(H, 64, HD, dtype=torch.float64)
sum_sp = torch.zeros(H, 64, 13, HD, dtype=torch.float64)
cnt_sp = torch.zeros(64, 13, dtype=torch.float64)
with torch.no_grad():
    for i in range(0, len(dev), BS):
        rows = dev[i:i + BS]
        b, a = val.tensors(rows)
        o = hk.run(b, a, keep=("heads",))
        h0 = o.heads[0].double()  # (B, H, 64, HD)
        sum_sq += h0.sum(0)
        oh = torch.nn.functional.one_hot(b, 13).double()  # (B, 64, 13)
        sum_sp += torch.einsum("bhsd,bsc->hscd", h0, oh)
        cnt_sp += oh.sum(0)
mean_sq = (sum_sq / len(dev)).float()  # (H, 64, HD)
mean_glob = mean_sq.mean(1)  # (H, HD)
mean_sp = (sum_sp / cnt_sp[None, :, :, None].clamp_min(1)).float()
# where a (square, piece) never occurred in dev, fall back to the square mean
mean_sp = torch.where(cnt_sp[None, :, :, None] > 0, mean_sp, mean_sq[:, :, None, :])

b_all, a_all = val.tensors(test)
mask, tgt = val.masks(test)
base_pol, _ = hk.batched(b_all, a_all, bs=BS)
base = score(base_pol, mask, tgt)
base_lp = torch.log_softmax(base_pol.masked_fill(~mask, float("-inf")), -1)
base_top = base_lp.argmax(1)


def measure(pol):
    s = score(pol, mask, tgt)
    lp = torch.log_softmax(pol.masked_fill(~mask, float("-inf")), -1)
    kl = (base_lp.exp() * (base_lp - lp).masked_fill(~mask, 0)).sum(1)
    return {"agreement": s[0], "ce": s[1], "kl": float(kl.mean()), "top_move_changes": float((lp.argmax(1) != base_top).float().mean())}


res["baseline"] = {"agreement": base[0], "ce": base[1]}
log(f"baseline {base}")
# per-row real outputs of layer 1 (for resample)
real = torch.cat([o.heads[0] for o in outputs(test)])  # (N, H, 64, HD)
perm = torch.roll(torch.arange(N), 1)

subs = {}
for h in hs:
    name = f"L1.{h + 1}"
    subs[name] = {}
    cands = {
        "zero": "zero",
        "mean (global)": mean_glob[h],
        "mean at the square": mean_sq[h][None].expand(N, -1, -1),
        "lookup: mean given square and piece": mean_sp[h][torch.arange(64)[None, :], b_all],  # (N, 64, HD)
        "resample: another position's output": real[perm, h],
    }
    for k, t in cands.items():
        pol, _ = hk.batched(b_all, a_all, bs=BS, head_patch={(0, h): t})
        subs[name][k] = measure(pol)
        log(f"{name} {k}: {subs[name][k]}")
# both heads at once with the lookup substitute and with mean
for k, mk in [("mean (global)", lambda h: mean_glob[h]), ("lookup: mean given square and piece", lambda h: mean_sp[h][torch.arange(64)[None, :], b_all])]:
    pol, _ = hk.batched(b_all, a_all, bs=BS, head_patch={(0, h): mk(h) for h in hs})
    subs.setdefault("both", {})[k] = measure(pol)
    log(f"both {k}: {subs['both'][k]}")
res["substitutes"] = subs

# ---- norm share of the residual after layer 1 (before its MLP and after)
with torch.no_grad():
    b, a = val.tensors(test[:300])
    o = hk.run(b, a, keep=("heads", "resid"))
    emb = o.resid["emb"]
    mid = o.resid[(0, "mid")]
    post = o.resid[(0, "post")]
    share = {}
    tot = (mid ** 2).sum(-1)
    share["embedding"] = float(((emb * mid).sum(-1) / tot).mean())
    for h in range(H):
        w = hk.head_write(0, h, o.heads[0][:, h])
        share[f"L1.{h + 1}"] = float(((w * mid).sum(-1) / tot).mean())  # projection share: sums to 1 over parts
    res["norm_share_after_layer1_attention"] = share
    res["norm"] = {"embedding": float(emb.norm(dim=-1).mean()), "after layer-1 attention": float(mid.norm(dim=-1).mean()),
                   "after layer 1": float(post.norm(dim=-1).mean())}
log("norm share", res["norm_share_after_layer1_attention"], res["norm"])


# ---- probes on the residual after layer 1, intact vs head mean-ablated
def resid_after1(rows, patch=None):
    xs = []
    with torch.no_grad():
        for i in range(0, len(rows), BS):
            b, a = val.tensors(rows[i:i + BS])
            o = hk.run(b, a, keep=("resid",), head_patch=patch or {})
            xs.append(o.resid[(0, "post")])
    return torch.cat(xs)


def auc(s, pos):
    order = torch.argsort(s)
    r = torch.empty(len(s), dtype=torch.float64)
    r[order] = torch.arange(1, len(s) + 1, dtype=torch.float64)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def targets(rows):
    from pt.relations import relations
    b, _ = val.tensors(rows)
    att = relations(b)[:, 8]
    own, opp = (b >= 1) & (b <= 6), b >= 7
    return b, (att & opp[:, :, None]).any(1), (att & own[:, :, None]).any(1)


def probe_all(Xtr, Xte, ttr, tte):
    g = torch.Generator().manual_seed(2)
    str_, ste = torch.randint(0, 64, (len(Xtr), 16), generator=g), torch.randint(0, 64, (len(Xte), 16), generator=g)
    pick = lambda X, s: torch.gather(X, 1, s[:, :, None].expand(-1, -1, X.shape[-1])).reshape(-1, X.shape[-1]).double()
    pk = lambda T, s: torch.gather(T.long(), 1, s).reshape(-1)
    A, B_ = pick(Xtr, str_), pick(Xte, ste)
    mu, sd = A.mean(0), A.std(0) + 1e-6
    A, B_ = (A - mu) / sd, (B_ - mu) / sd
    A1, B1 = torch.cat([A, torch.ones(len(A), 1, dtype=A.dtype)], 1), torch.cat([B_, torch.ones(len(B_), 1, dtype=A.dtype)], 1)
    G = torch.linalg.inv(A1.T @ A1 + torch.eye(A1.shape[1], dtype=A.dtype))
    outp = {}
    Y = torch.nn.functional.one_hot(pk(ttr[0], str_), 13).double()
    outp["piece (accuracy)"] = float(((B1 @ (G @ (A1.T @ Y))).argmax(1) == pk(tte[0], ste)).double().mean())
    for nm, j in [("attacked by opponent (AUC)", 1), ("defended (AUC)", 2)]:
        w = G @ (A1.T @ pk(ttr[j], str_).double())
        outp[nm] = auc(B1 @ w, pk(tte[j], ste).bool())
    return outp


ptr, pte = dev[:1500], test[:500]
Ttr, Tte = targets(ptr), targets(pte)
probes = {"intact": probe_all(resid_after1(ptr), resid_after1(pte), Ttr, Tte)}
for h in hs:
    pt = {(0, h): mean_glob[h]}
    probes[f"L1.{h + 1} mean-ablated"] = probe_all(resid_after1(ptr, pt), resid_after1(pte, pt), Ttr, Tte)
pt = {(0, h): mean_glob[h] for h in hs}
probes["both mean-ablated"] = probe_all(resid_after1(ptr, pt), resid_after1(pte, pt), Ttr, Tte)
res["probes_after_layer1"] = probes
log("probes", probes)

# ---- readers: weight composition
blocks = hk.m.blocks
rng = torch.Generator().manual_seed(3)


def comp(WX, WO):
    return float(torch.linalg.matrix_norm(WX @ WO) / (torch.linalg.matrix_norm(WX) * torch.linalg.matrix_norm(WO)))


readers = {}
for h in hs:
    WO = blocks[0].proj.weight[:, h * HD:(h + 1) * HD]  # (D, HD)
    WR = torch.randn(D, HD, generator=rng)
    rows_ = []
    for li in range(1, L):
        g = blocks[li].n1.weight
        Wqkv = blocks[li].qkv.weight * g[None]  # (3D, D)
        for hh in range(H):
            e = {"layer": li + 1, "head": hh + 1}
            for nm, off in [("q", 0), ("k", D), ("v", 2 * D)]:
                WX = Wqkv[off + hh * HD: off + (hh + 1) * HD]
                e[nm] = comp(WX, WO)
                e[nm + "_random"] = comp(WX, WR)
            rows_.append(e)
        up = blocks[li].up.weight * blocks[li].n2.weight[None]
        rows_.append({"layer": li + 1, "head": "mlp", "in": comp(up, WO), "in_random": comp(up, WR)})
    readers[f"L1.{h + 1}"] = rows_
res["composition"] = readers

# ---- readers: causal (change in later attention when the head is mean-ablated)
rr = test[:NR]
b, a = val.tensors(rr)
own = ((b >= 1) & (b <= 6)).float()[:, None, :]
with torch.no_grad():
    o0 = hk.run(b, a, keep=("attn",))
    causal = {}
    for h in hs:
        o1 = hk.run(b, a, keep=("attn",), head_patch={(0, h): mean_glob[h]})
        rows_ = []
        for li in range(1, L):
            tv = 0.5 * (o0.attn[li] - o1.attn[li]).abs().sum(-1)  # (B, H, 64)
            tvh = (tv * own).sum((0, 2)) / own.sum((0, 2))
            for hh in range(H):
                rows_.append({"layer": li + 1, "head": hh + 1, "attention_tv": float(tvh[hh])})
        causal[f"L1.{h + 1}"] = rows_
res["attention_change"] = causal

# ---- where: mean-ablate only on some squares
with torch.no_grad():
    groups = {}
    fsq, tsq = base_top // 64, base_top % 64
    own_all, opp_all = (b_all >= 1) & (b_all <= 6), b_all >= 7
    ar = torch.arange(64)[None]
    groups["top move from-square"] = ar == fsq[:, None]
    groups["top move to-square"] = ar == tsq[:, None]
    groups["other own pieces"] = own_all & ~groups["top move from-square"]
    groups["opponent pieces"] = opp_all & ~groups["top move to-square"]
    groups["empty squares"] = (b_all == 0) & ~groups["top move to-square"]
    where = {}
    for h in hs:
        where[f"L1.{h + 1}"] = {}
        for gname, gm in groups.items():
            t = torch.where(gm[:, :, None], mean_glob[h][None, None], real[:, h])
            pol, _ = hk.batched(b_all, a_all, bs=BS, head_patch={(0, h): t})
            where[f"L1.{h + 1}"][gname] = measure(pol)
        log(f"where L1.{h + 1}: " + "; ".join(f"{k} KL {v['kl']:.3f}" for k, v in where[f"L1.{h + 1}"].items()))
    res["where"] = where
    res["where_group_sizes"] = {k: float(v.float().sum(1).mean()) for k, v in groups.items()}

json.dump(res, open(out + ".json", "w"), indent=1)
log("wrote", out + ".json")
