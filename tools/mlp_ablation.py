"""What the MLPs do, layer by layer, next to the attention (CPU).

    PYTHONPATH=. python tools/mlp_ablation.py weights/n9_full_ema experiments/interp/mlp_n9

On 1,000 'test' rows (means from 1,000 'dev' rows; tools/hooked.py), per layer:
  size        mean norm of the MLP's output and of the attention's output, against the residual they add to
  ablations   the layer's MLP output, and separately its whole attention output, replaced by
              zero / its mean over positions and squares / its mean at that square / its mean given the square
              and the piece on it ("lookup": a context-free table, as in A2)
              -> agreement with Stockfish, cross-entropy, KL from the intact policy, top-move changes,
              KL by stratum (Stockfish's best move is a capture / quiet / gives check; in check; endgame)
  mistakes    mean-ablate each layer's MLP on puzzle first-move failures (300, puzzle 'test' split) and
              successes (300): share of failures where the solution becomes the top move, share of successes
              that break. (Uses experiments/interp/mistakes_n9_puzzles.csv from A3.)
"""

import csv
import json
import sys

import chess
import numpy as np
import torch

from pawn.board import encode_fen, uci_to_idx
from pt.engine import legal_moves
from tools.hooked import PIECE_VAL, Hooked, Val, board_of, score, splits

torch.set_num_threads(4)
src, out = sys.argv[1], sys.argv[2]
cat = sys.argv[3] if len(sys.argv) > 3 else "experiments/interp/mistakes_n9_puzzles.csv"
hk = Hooked(src)
L, D = hk.L, hk.D
val = Val()
sp = splits(len(val))
TEST, DEV = sp["test"][:1000], sp["dev"][:1000]
BS = 100
log = lambda *a: print(*a, flush=True)


def strata(rows):
    cap, chk, inchk, end = [], [], [], []
    for i in rows:
        bd = board_of(val.boards[i], val.aux[i])
        mv = chess.Move(val.best(i) // 64, val.best(i) % 64)
        pc = bd.piece_at(mv.from_square)
        if pc and pc.piece_type == chess.PAWN and chess.square_rank(mv.to_square) == 7:
            mv.promotion = chess.QUEEN
        cap.append(bd.is_capture(mv))
        chk.append(bd.gives_check(mv) if mv in bd.legal_moves else False)
        inchk.append(bd.is_check())
        heavy = sum(abs(float(PIECE_VAL[p])) for p in val.boards[i] if p not in (0, 1, 6, 7, 12))
        end.append(heavy <= 13)
    cap, chk, inchk, end = map(np.array, (cap, chk, inchk, end))
    return {"capture": cap, "quiet": ~cap & ~chk, "check": chk, "in check": inchk, "endgame": end}


# ---- means of every layer's MLP and attention outputs: global, per square, per (square, piece)
S = {k: torch.zeros(L, 64, 13, D, dtype=torch.float64) for k in ("mlp", "attn")}
C = torch.zeros(64, 13, dtype=torch.float64)
with torch.no_grad():
    for i in range(0, len(DEV), BS):
        b, a = val.tensors(DEV[i:i + BS])
        o = hk.run(b, a, keep=("mlp_out", "attn_out"))
        oh = torch.nn.functional.one_hot(b, 13).double()
        C += oh.sum(0)
        for li in range(L):
            S["mlp"][li] += torch.einsum("bsd,bsc->scd", o.mlp_out[li].double(), oh)
            S["attn"][li] += torch.einsum("bsd,bsc->scd", o.attn_out[li].double(), oh)
means = {}
for k in S:
    tot = S[k].sum(2)  # (L, 64, D)
    cnt_sq = C.sum(1)  # (64,)
    sq = tot / cnt_sq[None, :, None]
    glob = tot.sum(1) / cnt_sq.sum()
    sp_ = S[k] / C[None, :, :, None].clamp_min(1)
    sp_ = torch.where(C[None, :, :, None] > 0, sp_, sq[:, :, None, :])
    means[k] = {"global": glob.float(), "square": sq.float(), "lookup": sp_.float()}

b_all, a_all = val.tensors(TEST)
mask, tgt = val.masks(TEST)
st = strata(TEST)
res = {"model": src, "strata_sizes": {k: int(v.sum()) for k, v in st.items()}}
with torch.no_grad():
    base_pol = []
    norms = {"mlp": torch.zeros(L), "attn": torch.zeros(L), "resid": torch.zeros(L)}
    for i in range(0, len(TEST), BS):
        o = hk.run(b_all[i:i + BS], a_all[i:i + BS], keep=("mlp_out", "attn_out", "resid"))
        base_pol.append(o.pol)
        for li in range(L):
            norms["mlp"][li] += o.mlp_out[li].norm(dim=-1).mean() * len(o.pol) / len(TEST)
            norms["attn"][li] += o.attn_out[li].norm(dim=-1).mean() * len(o.pol) / len(TEST)
            norms["resid"][li] += o.resid[(li, "post")].norm(dim=-1).mean() * len(o.pol) / len(TEST)
    base_pol = torch.cat(base_pol)
base = score(base_pol, mask, tgt)
base_lp = torch.log_softmax(base_pol.masked_fill(~mask, float("-inf")), -1)
res["baseline"] = {"agreement": base[0], "ce": base[1]}
res["norms"] = {k: v.tolist() for k, v in norms.items()}
log("baseline", base, "norms", {k: [round(x) for x in v.tolist()] for k, v in norms.items()})


def run_patch(kind, li, how):
    pols = []
    with torch.no_grad():
        for i in range(0, len(TEST), BS):
            bb = b_all[i:i + BS]
            if how == "zero":
                t = "zero"
            elif how == "global":
                t = means[kind]["global"][li]
            elif how == "square":
                t = means[kind]["square"][li][None]
            else:
                t = means[kind]["lookup"][li][torch.arange(64)[None], bb]
            kw = {"mlp_patch": {li: t}} if kind == "mlp" else {"attn_out_patch": {li: t}}
            pols.append(hk.run(bb, a_all[i:i + BS], **kw).pol)
    p = torch.cat(pols)
    s = score(p, mask, tgt)
    lp = torch.log_softmax(p.masked_fill(~mask, float("-inf")), -1)
    kl = (base_lp.exp() * (base_lp - lp).masked_fill(~mask, 0)).sum(1)
    return {"agreement": s[0], "ce": s[1], "kl": float(kl.mean()), "top_move_changes": float((lp.argmax(1) != base_lp.argmax(1)).float().mean()),
            "kl_by_stratum": {k: float(kl[torch.tensor(v)].mean()) for k, v in st.items() if v.any()}}


res["layers"] = []
for li in range(L):
    e = {"layer": li + 1}
    for kind in ("mlp", "attn"):
        e[kind] = {how: run_patch(kind, li, how) for how in ("zero", "global", "square", "lookup")}
    res["layers"].append(e)
    log(f"L{li + 1}: MLP mean KL {e['mlp']['global']['kl']:.3f} lookup {e['mlp']['lookup']['kl']:.3f} | attn mean KL {e['attn']['global']['kl']:.3f} lookup {e['attn']['lookup']['kl']:.3f}")

# ---- MLP ablation on puzzle failures and successes
rows = [r for r in csv.DictReader(open(cat)) if r["split"] == "test"]
fails = [r for r in rows if r["first_move_ok"] == "0"][:300]
succ = [r for r in rows if r["first_move_ok"] == "1"][:300]


def puzzle_tensors(group):
    bds = [chess.Board(r["fen"]) for r in group]
    e = [encode_fen(bd.fen()) for bd in bds]
    b = torch.tensor(np.stack([x[0] for x in e]).astype(np.int64))
    a = torch.tensor(np.array([(x[1], x[2]) for x in e], dtype=np.int64))
    lgl = [[i for i, _ in legal_moves(bd, x[3])] for bd, x in zip(bds, e)]
    sol = [uci_to_idx(r["solution_first_move"], x[3]) for r, x in zip(group, e)]
    return b, a, lgl, sol


def top_is_solution(pol, lgl, sol):
    return np.array([lg[int(pol[k, lg].argmax())] == s for k, (lg, s) in enumerate(zip(lgl, sol))])


fb, fa, fl, fs = puzzle_tensors(fails)
sb, sa, sl, ss = puzzle_tensors(succ)
with torch.no_grad():
    f0 = top_is_solution(hk.batched(fb, fa)[0], fl, fs).mean()
    s0 = top_is_solution(hk.batched(sb, sa)[0], sl, ss).mean()
res["puzzles"] = {"failures": len(fails), "successes": len(succ), "baseline: failures now right": float(f0), "baseline: successes right": float(s0), "per layer": []}
for li in range(L):
    with torch.no_grad():
        pf = hk.batched(fb, fa, mlp_patch={li: means["mlp"]["global"][li]})[0]
        ps = hk.batched(sb, sa, mlp_patch={li: means["mlp"]["global"][li]})[0]
    res["puzzles"]["per layer"].append({"layer": li + 1, "failures fixed": float(top_is_solution(pf, fl, fs).mean()),
                                        "successes broken": float(1 - top_is_solution(ps, sl, ss).mean())})
log("puzzles", res["puzzles"])
json.dump(res, open(out + ".json", "w"), indent=1)
log("wrote", out + ".json")
