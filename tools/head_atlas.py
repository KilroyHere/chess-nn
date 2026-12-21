"""Head atlas: the same profile for every attention head of a checkpoint (CPU).

    PYTHONPATH=. python tools/head_atlas.py weights/n9_full_ema experiments/interp/atlas_n9 [n_pattern n_ablate]

Positions come from the fixed splits in tools/hooked.py: probes train on 'dev' rows and are scored on 'test'
rows; pattern statistics, attribution and ablations use 'test' rows. Per head (queries = squares holding a
piece of the side to move, as in REPORT.md):

  pattern   entropy (nats), share on the query's own square, expected king-distance to the attended square,
            share on squares in each of the 10 relations of pt/relations.py against chance (uniform over the
            64 squares), share by the kind of piece on the key square against that kind's share of squares
  told vs learned
            total-variation distance from the full attention to softmax(position table + relation input)
            ("biases only") and to softmax(content q.k) ("content only"); and the share of the across-key
            variance of the attention logit that each part carries
  writes    size of the head's write against the residual right after that layer's attention; direct logit attribution (DLA) to the
            network's top move: gradient of that move's logit w.r.t. the final residual, dotted with the
            head's write (first order through the final norm; direct path only, later layers ignored), split
            into the move's from-square, to-square and the other squares; and DLA to the top move minus DLA
            averaged over the legal moves (does it single out the chosen move?)
  output probes
            linear probes (ridge, standardised inputs) on the head's output vector per square: attacked by the
            opponent, defended by own pieces, from-square and to-square of Stockfish's best move; per position
            (output averaged over squares): in check, material balance
  ablation  mean ablation (output replaced by its mean over positions and squares): change in agreement
            with Stockfish's best move, in cross-entropy to Stockfish's move distribution, mean KL from the
            unablated policy, share of positions whose top move changes; KL split by stratum (Stockfish's
            best move is a capture / quiet / gives check; side to move in check; endgame)
Then a one-line role where a rule below fires, "distributed" otherwise (see ROLE RULES).
"""

import json
import sys
import time

import chess
import numpy as np
import torch
import torch.nn.functional as F

from pt.relations import NAMES as REL_NAMES
from tools.hooked import PIECE_VAL, Hooked, Val, board_of, splits

torch.set_num_threads(4)
torch.manual_seed(0)
src, out = sys.argv[1], sys.argv[2]
N_PAT = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
N_ABL = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
N_PROBE_TR = 2000
BS = 100

hk = Hooked(src)
L, H, D, HD = hk.L, hk.H, hk.D, hk.HD
val = Val()
sp = splits(len(val))
test = sp["test"][:max(N_PAT, N_ABL)]
dev = sp["dev"][:N_PROBE_TR]
log = lambda *a: print(*a, flush=True)
t0 = time.time()

KINDS = ["empty"] + [f"own {p}" for p in "PNBRQK"] + [f"opp {p}" for p in "PNBRQK"]
r_, f_ = np.arange(64) // 8, np.arange(64) % 8
KDIST = torch.tensor(np.maximum(np.abs(r_[None] - r_[:, None]), np.abs(f_[None] - f_[:, None])), dtype=torch.float32)
CATS = {"knight offset": torch.tensor(np.abs(r_[None] - r_[:, None]) * np.abs(f_[None] - f_[:, None]) == 2),
        "own file, behind": torch.tensor((f_[None] == f_[:, None]) & (r_[None] < r_[:, None])),
        "diagonal neighbour": torch.tensor((np.abs(r_[None] - r_[:, None]) == 1) & (np.abs(f_[None] - f_[:, None]) == 1))}


def strata(rows):
    """Boolean masks over rows: Stockfish's best move is a capture / quiet / gives check; in check; endgame."""
    cap, chk, inchk, end = [], [], [], []
    for i in rows:
        bd = board_of(val.boards[i], val.aux[i])
        mv = chess.Move(val.best(i) // 64, val.best(i) % 64)
        if bd.piece_at(mv.from_square) and bd.piece_at(mv.from_square).piece_type == chess.PAWN and chess.square_rank(mv.to_square) == 7:
            mv.promotion = chess.QUEEN
        cap.append(bd.is_capture(mv))
        chk.append(bd.gives_check(mv) if mv in bd.legal_moves else False)
        inchk.append(bd.is_check())
        b = val.boards[i]
        heavy = sum(abs(float(PIECE_VAL[p])) for p in b if p not in (0, 1, 6, 7, 12))  # non-pawn, non-king material
        end.append(heavy <= 13)
    cap, chk, inchk, end = map(np.array, (cap, chk, inchk, end))
    return {"capture": cap, "quiet": ~cap & ~chk, "check": chk, "in check": inchk, "endgame": end}


def ridge_probe(Xtr, ytr, Xte, yte, kind, lam=1.0):
    """Closed-form ridge on standardised inputs. kind 'bin' -> AUC,
    'reg' -> R^2 on the test rows."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, Bt = (Xtr - mu) / sd, (Xte - mu) / sd
    A = torch.cat([A, torch.ones(len(A), 1)], 1)
    Bt = torch.cat([Bt, torch.ones(len(Bt), 1)], 1)
    A, Bt, yt = A.double(), Bt.double(), ytr.double()
    w = torch.linalg.solve(A.T @ A + lam * torch.eye(A.shape[1], dtype=torch.float64), A.T @ yt)
    z = Bt @ w
    if kind == "bin":
        return auc(z, yte.bool())
    yte = yte.double()
    return float(1 - ((z - yte) ** 2).mean() / yte.var())


def auc(score_, pos):
    """Area under the ROC curve (ties averaged): threshold-free, so rare targets are scored fairly."""
    order = torch.argsort(score_)
    ranks = torch.empty(len(score_), dtype=torch.float64)
    ranks[order] = torch.arange(1, len(score_) + 1, dtype=torch.float64)
    npos, nneg = int(pos.sum()), int((~pos).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    return float((ranks[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def sq_targets(rows):
    b, a = val.tensors(rows)
    from pt.relations import relations
    rel = relations(b)
    own, opp = (b >= 1) & (b <= 6), b >= 7
    att = rel[:, 8]
    best = torch.tensor([val.best(i) for i in rows])
    king = b == 6
    atk = (att & opp[:, :, None]).any(1)
    return {"attacked by opponent": atk, "defended by own": (att & own[:, :, None]).any(1),
            "Stockfish from-square": F.one_hot(best // 64, 64).bool(), "Stockfish to-square": F.one_hot(best % 64, 64).bool(),
            "in check": (atk & king).any(1), "material": PIECE_VAL[b].sum(1)}


# ------------------------------------------------------------------ pass 1: patterns, told-vs-learned, DLA
def zeros(*s):
    return torch.zeros(*s, dtype=torch.float64)


acc = {k: zeros(L, H) for k in ["n", "entropy", "self", "dist", "tv_bias", "tv_content", "var_content", "var_pos", "var_rel",
                                "write_ratio", "dla_top", "dla_from", "dla_to", "dla_other", "dla_sel"]}
acc["rel"] = zeros(L, H, len(REL_NAMES))
acc["rel_chance"] = zeros(len(REL_NAMES))
acc["kind"] = zeros(L, H, 13)
acc["kind_share"] = zeros(13)
acc["cats"] = zeros(L, H, len(CATS))
acc["cats_chance"] = zeros(len(CATS))
nq_total = 0
pat_rows = test[:N_PAT]
for i0 in range(0, len(pat_rows), BS):
    rows = pat_rows[i0:i0 + BS]
    b, a = val.tensors(rows)
    with torch.no_grad():
        o = hk.run(b, a, keep=("attn", "parts", "heads", "resid"))
        from pt.relations import relations
        rel = relations(b).float()  # (B, R, 64, 64)
    legal = torch.zeros(len(rows), 4096, dtype=torch.bool)
    for r, i in enumerate(rows):
        legal[r, val.legal(i)] = True
    top = o.pol.masked_fill(~legal, float("-inf")).argmax(1)
    xf = o.resid[(L - 1, "post")]
    g_top = hk.move_logit_grad(xf, top)  # (B, 64, D)
    # gradient of the mean legal-move logit, for selectivity
    xg = xf.detach().requires_grad_(True)
    pl = hk.policy_from(xg)
    ((pl * legal).sum(1) / legal.sum(1)).sum().backward()
    g_avg = xg.grad
    with torch.no_grad():
        own = (b >= 1) & (b <= 6)  # (B, 64) queries
        nq = own.sum()
        nq_total += int(nq)
        key_kind = F.one_hot(b, 13).float()  # (B, 64, 13)
        acc["kind_share"] += key_kind.sum((0, 1)).double()
        acc["rel_chance"] += (rel.mean(-1) * own[:, None]).sum((0, 2)).double()  # uniform attention over keys
        for ci, msk in enumerate(CATS.values()):
            acc["cats_chance"][ci] += float((msk.float().mean(-1)[None].expand(len(rows), -1) * own).sum())
        fsq, tsq = top // 64, top % 64
        for li in range(L):
            p = o.attn[li]  # (B, H, 64, 64)
            pr = o.parts[li]
            ownf = own[:, None, :].float()  # (B,1,64)
            ent = -(p * torch.log(p + 1e-12)).sum(-1)
            acc["entropy"][li] += (ent * ownf).sum((0, 2)).double()
            acc["self"][li] += (torch.diagonal(p, dim1=-2, dim2=-1) * ownf).sum((0, 2)).double()
            acc["dist"][li] += ((p * KDIST).sum(-1) * ownf).sum((0, 2)).double()
            acc["rel"][li] += torch.einsum("bhqk,brqk,bq->hr", p, rel, own.float()).double()
            acc["kind"][li] += torch.einsum("bhqk,bkc,bq->hc", p, key_kind, own.float()).double()
            for ci, msk in enumerate(CATS.values()):
                acc["cats"][li, :, ci] += ((p * msk.float()).sum(-1) * ownf).sum((0, 2)).double()
            bias_only = torch.softmax(pr["pos"] + pr["rel"], -1)
            cont_only = torch.softmax(pr["content"], -1)
            acc["tv_bias"][li] += ((0.5 * (p - bias_only).abs().sum(-1)) * ownf).sum((0, 2)).double()
            acc["tv_content"][li] += ((0.5 * (p - cont_only).abs().sum(-1)) * ownf).sum((0, 2)).double()
            for nm in ["content", "pos", "rel"]:
                v_ = pr[nm].expand_as(p).var(-1)
                acc["var_" + nm][li] += (v_ * ownf).sum((0, 2)).double()
            # writes
            prev = o.resid[(li, "mid")]  # the residual right after this layer's attention
            for h in range(H):
                w = hk.head_write(li, h, o.heads[li][:, h])  # (B, 64, D)
                acc["write_ratio"][li, h] += float((w.norm(dim=-1) / prev.norm(dim=-1)).mean() * len(rows))
                contrib = (g_top * w).sum(-1)  # (B, 64)
                tot = contrib.sum(1)
                fr = contrib.gather(1, fsq[:, None])[:, 0]
                to = contrib.gather(1, tsq[:, None])[:, 0]
                acc["dla_top"][li, h] += float(tot.sum())
                acc["dla_from"][li, h] += float(fr.sum())
                acc["dla_to"][li, h] += float(to.sum())
                acc["dla_other"][li, h] += float((tot - fr - to).sum())
                acc["dla_sel"][li, h] += float((tot - (g_avg * w).sum((1, 2))).sum())
    log(f"pattern pass {i0 + len(rows)}/{len(pat_rows)}  {time.time() - t0:.0f}s")

npat = len(pat_rows)
heads = []
for li in range(L):
    for h in range(H):
        e = {"layer": li + 1, "head": h + 1}
        e["entropy"] = float(acc["entropy"][li, h] / nq_total)
        e["own_square"] = float(acc["self"][li, h] / nq_total)
        e["mean_distance"] = float(acc["dist"][li, h] / nq_total)
        e["relations"] = {n: {"share": float(acc["rel"][li, h, r] / nq_total), "chance": float(acc["rel_chance"][r] / nq_total)}
                          for r, n in enumerate(REL_NAMES)}
        share = acc["kind_share"] / acc["kind_share"].sum()
        e["key_kind"] = {k: {"share": float(acc["kind"][li, h, c] / nq_total), "lift": float(acc["kind"][li, h, c] / nq_total / max(float(share[c]), 1e-9))}
                         for c, k in enumerate(KINDS)}
        e["offsets"] = {k: {"share": float(acc["cats"][li, h, ci] / nq_total), "chance": float(acc["cats_chance"][ci] / nq_total)} for ci, k in enumerate(CATS)}
        e["tv_to_biases_only"] = float(acc["tv_bias"][li, h] / nq_total)
        e["tv_to_content_only"] = float(acc["tv_content"][li, h] / nq_total)
        vs = np.array([float(acc["var_" + n][li, h]) for n in ["content", "pos", "rel"]])
        e["logit_variance_share"] = dict(zip(["content", "position table", "relation input"], (vs / vs.sum()).tolist()))
        e["write_over_residual"] = float(acc["write_ratio"][li, h] / npat)
        e["dla"] = {k: float(acc["dla_" + k][li, h] / npat) for k in ["top", "from", "to", "other", "sel"]}
        heads.append(e)
log(f"patterns done {time.time() - t0:.0f}s")

# ------------------------------------------------------------------ pass 2: probes on head outputs
def collect_heads(rows):
    outs = [[] for _ in range(L)]
    with torch.no_grad():
        for i0 in range(0, len(rows), BS):
            b, a = val.tensors(rows[i0:i0 + BS])
            o = hk.run(b, a, keep=("heads",))
            for li in range(L):
                outs[li].append(o.heads[li])
    return [torch.cat(x) for x in outs]  # each (N, H, 64, HD)


n_pr_te = min(1000, len(test))
pr_te = test[:n_pr_te]
Htr, Hte = collect_heads(dev), collect_heads(pr_te)
Ttr, Tte = sq_targets(dev), sq_targets(pr_te)
g = torch.Generator().manual_seed(1)
sq_tr = torch.randint(0, 64, (len(dev), 16), generator=g)
sq_te = torch.randint(0, 64, (n_pr_te, 16), generator=g)
probe_names = ["attacked by opponent", "defended by own", "Stockfish from-square", "Stockfish to-square", "in check", "material"]
base_resid = {}
for li in range(L):
    for h in range(H):
        e = heads[li * H + h]
        e["probes"] = {}
        Xtr_all, Xte_all = Htr[li][:, h], Hte[li][:, h]  # (N, 64, HD)
        for nm in probe_names:
            if nm in ("in check", "material"):
                Xtr, Xte = Xtr_all.mean(1), Xte_all.mean(1)
                ytr, yte = Ttr[nm], Tte[nm]
                kind = "bin" if nm == "in check" else "reg"
            else:
                Xtr = torch.gather(Xtr_all, 1, sq_tr[:, :, None].expand(-1, -1, HD)).reshape(-1, HD)
                Xte = torch.gather(Xte_all, 1, sq_te[:, :, None].expand(-1, -1, HD)).reshape(-1, HD)
                ytr = torch.gather(Ttr[nm].long(), 1, sq_tr).reshape(-1)
                yte = torch.gather(Tte[nm].long(), 1, sq_te).reshape(-1)
                kind = "bin"
            e["probes"][nm] = ridge_probe(Xtr.double(), ytr.double(), Xte.double(), yte.double(), kind)
del Htr, Hte
log(f"probes done {time.time() - t0:.0f}s")

# ------------------------------------------------------------------ pass 3: mean ablation
abl_rows = test[:N_ABL]
b_all, a_all = val.tensors(abl_rows)
means = hk.head_means(*val.tensors(dev[:1000]))
mask, tgt = val.masks(abl_rows)
base_pol, _ = hk.batched(b_all, a_all, bs=BS)
base_lp = torch.log_softmax(base_pol.masked_fill(~mask, float("-inf")), -1)
from tools.hooked import score
base = score(base_pol, mask, tgt)
st = strata(abl_rows)
log(f"baseline agreement {base[0]:.3f} ce {base[1]:.3f}; strata sizes " + ", ".join(f"{k} {int(v.sum())}" for k, v in st.items()))


def kl_rows(pol):
    lp = torch.log_softmax(pol.masked_fill(~mask, float("-inf")), -1)
    return (base_lp.exp() * (base_lp - lp).masked_fill(~mask, 0)).sum(1)


for li in range(L):
    for h in range(H):
        pol, _ = hk.batched(b_all, a_all, bs=BS, head_patch={(li, h): means[(li, h)]})
        s = score(pol, mask, tgt)
        kl = kl_rows(pol)
        flip = (pol.masked_fill(~mask, float("-inf")).argmax(1) != base_pol.masked_fill(~mask, float("-inf")).argmax(1)).float()
        heads[li * H + h]["ablation"] = {"d_agreement": s[0] - base[0], "d_ce": s[1] - base[1], "kl": float(kl.mean()),
                                         "top_move_changes": float(flip.mean()),
                                         "kl_by_stratum": {k: float(kl[torch.tensor(v)].mean()) if v.any() else None for k, v in st.items()}}
    log(f"ablation layer {li + 1}/{L}  {time.time() - t0:.0f}s")


# ------------------------------------------------------------------ roles
def role(e):
    """ROLE RULES (first that fires; thresholds fixed before looking at the 1M model):
    self      own_square >= 0.4
    reads R   share on relation R >= 0.3 and lift >= 4 (R from pt/relations.py), "(told)" when biases-only
              attention is closer to the full pattern than content-only is
    tracks K  lift on key kind K >= 6 and share >= 0.1
    offset C  share on offset category C >= 0.3 and lift >= 4
    diffuse   entropy >= 0.9 * ln(64)
    otherwise distributed. 'critical' is prefixed when ablation changes the top move in >= 10% of positions."""
    told = e["tv_to_biases_only"] < e["tv_to_content_only"]
    r = None
    if e["own_square"] >= 0.4:
        r = f"self ({e['own_square']:.0%} on own square)"
    if r is None:
        best = max(e["relations"].items(), key=lambda kv: kv[1]["share"] / max(kv[1]["chance"], 1e-9) if kv[1]["share"] >= 0.3 else 0)
        n, v = best
        if v["share"] >= 0.3 and v["share"] / max(v["chance"], 1e-9) >= 4:
            r = f"reads {n} ({v['share']:.0%} vs {v['chance']:.0%}){' (told)' if told else ' (learned)'}"
    if r is None:
        kk = max(((k, v) for k, v in e["key_kind"].items() if k != "empty"), key=lambda kv: kv[1]["lift"])
        if kk[1]["lift"] >= 6 and kk[1]["share"] >= 0.1:
            r = f"tracks {kk[0]} (lift {kk[1]['lift']:.1f}){' (told)' if told else ' (learned)'}"
    if r is None:
        for k, v in e["offsets"].items():
            if v["share"] >= 0.3 and v["share"] / max(v["chance"], 1e-9) >= 4:
                r = f"offset: {k} ({v['share']:.0%} vs {v['chance']:.0%}){' (told)' if told else ' (learned)'}"
                break
    if r is None and e["entropy"] >= 0.9 * np.log(64):
        r = "diffuse"
    r = r or "distributed"
    if e["ablation"]["top_move_changes"] >= 0.10:
        r = "CRITICAL, " + r
    return r


for e in heads:
    e["role"] = role(e)

res = {"model": src, "positions": {"patterns": npat, "probe_train": len(dev), "probe_test": n_pr_te, "ablation": N_ABL},
       "baseline": {"agreement": base[0], "ce": base[1]}, "strata_sizes": {k: int(v.sum()) for k, v in st.items()}, "heads": heads}
json.dump(res, open(out + ".json", "w"), indent=1)

# ------------------------------------------------------------------ markdown table
rows_md = ["| Head | Role | Entropy | Own sq | Biases-only TV / content-only TV | Logit var: content / pos / rel | Write / resid | DLA top (from/to/other) | Probes: att / def / to-sq | Ablation: KL, top-move changes, d agree |",
           "|---|---|---|---|---|---|---|---|---|---|"]
for e in heads:
    lv = e["logit_variance_share"]
    d = e["dla"]
    pb = e["probes"]
    ab = e["ablation"]
    rows_md.append(f"| L{e['layer']}.{e['head']} | {e['role']} | {e['entropy']:.2f} | {e['own_square']:.0%} | {e['tv_to_biases_only']:.2f} / {e['tv_to_content_only']:.2f} | "
                   f"{lv['content']:.0%} / {lv['position table']:.0%} / {lv['relation input']:.0%} | {e['write_over_residual']:.3f} | "
                   f"{d['top']:+.2f} ({d['from']:+.2f}/{d['to']:+.2f}/{d['other']:+.2f}) | {pb['attacked by opponent']:.2f} / {pb['defended by own']:.2f} / {pb['Stockfish to-square']:.2f} | "
                   f"{ab['kl']:.3f}, {ab['top_move_changes']:.1%}, {ab['d_agreement']:+.1%} |")
open(out + ".md", "w").write(f"# Head atlas: {src}\n\nBaseline agreement with Stockfish {base[0]:.1%}, cross-entropy {base[1]:.3f}. "
                             f"Patterns and attribution on {npat} test positions, probes trained on {len(dev)} dev positions and scored on {n_pr_te} test positions, "
                             f"ablations on {N_ABL} test positions. Generated by tools/head_atlas.py.\n\n" + "\n".join(rows_md) + "\n")
log(f"wrote {out}.json/.md  {time.time() - t0:.0f}s")
