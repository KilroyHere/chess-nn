"""Train Pawn (PyTorch) on preprocessed shards (prep.py / pt.prep_chessbench format).

    python -m pt.train --name base --train 'data/evals/train_*.npz' --val data/evals/val.npz --positions 2000000

Reproduces the MLX recipe (Muon for 2-D block weights, AdamW without bias correction for the
rest, warmup / constant / linear decay, bf16 blocks with fp32 heads) and adds experiment flags.
"""

import argparse
import glob
import json
import os
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

from pt.engine import Engine, puzzle_accuracy
from pt.model import Config, Pawn, count_params, save
from pt.world import apply_moves

FIELDS = ("boards", "aux", "moves", "probs", "q", "value")
OPTIONAL = ("lines",)  # prep.py shards with multi-PV continuations
TEACHER_DIR = None  # --teacher-dir: precomputed teacher policies (pt/teacher_label.py), one file per shard


def shard_len(path):
    with np.load(path) as z:
        return len(z["value"])


def load_shards(paths, device):
    """Shard by shard onto the device (keeps host memory to about one shard), then concatenated there."""
    parts = {k: [] for k in FIELDS}
    for p in paths:
        with np.load(p) as z:
            for k in FIELDS + tuple(k for k in OPTIONAL if k in z.files):
                parts.setdefault(k, [])
                x = z[k]
                if k == "moves":
                    x = np.where(x == 65535, -1, x.astype(np.int32)).astype(np.int16)
                parts[k].append(torch.from_numpy(x).to(device))
            if TEACHER_DIR:  # a shard without a teacher file keeps its own target (no distillation on those rows)
                tp = os.path.join(TEACHER_DIR, os.path.basename(p))
                if os.path.exists(tp):
                    with np.load(tp) as t:
                        x = t["tprobs"]
                    assert len(x) == len(z["value"]), f"teacher file {tp} does not match {p}"
                else:
                    x = z["probs"]
                parts.setdefault("tprobs", []).append(torch.from_numpy(np.asarray(x, np.float16)).to(device))
    out = {k: torch.cat(v) if len(v) > 1 else v[0] for k, v in parts.items() if v}
    for k in OPTIONAL:  # a field only some shards carry is dropped rather than misaligned
        if k in out and len(out[k]) != len(out["value"]):
            del out[k]
    return out


def batch(d, idx):
    moves = d["moves"][idx].long()
    valid = moves >= 0
    lines = d["lines"][idx].long() if "lines" in d else None
    return (d["boards"][idx].long(), d["aux"][idx].long(), moves.clamp_min(0), valid, d["probs"][idx].float(),
            d["q"][idx].float(), d["value"][idx].float(), lines)


class ShardStream:
    """Yields resident groups of shards (as many as fit in `budget` positions), reshuffled every pass."""

    def __init__(self, paths, budget, device, seed):
        self.paths, self.budget, self.device = list(paths), budget, device
        self.lens = {p: shard_len(p) for p in self.paths}
        self.rng = np.random.default_rng(seed)
        self.total = sum(self.lens.values())

    def groups(self):
        while True:
            order = list(self.rng.permutation(self.paths))
            while order:
                g, n = [], 0
                while order and (not g or n + self.lens[order[0]] <= self.budget):
                    p = order.pop(0)
                    g.append(p)
                    n += self.lens[p]
                yield load_shards(g, self.device), n


def line_loss(lg, lines, mode, L, P):
    """Cross-entropy over all 4096 from/to slots for each predicted continuation move, averaged per line
    step and weighted 1, 1/2, 1/4... across steps (later moves of a line are less reliable).
    Returns (loss, top-1 accuracy of the first predicted move, i.e. the opponent's reply)."""
    if mode == "refine":  # lg: (B, iters, P, L, 4096) -> moves 1..L of each PV, every repeat weighted equally
        tgt = lines[:, :P, :L][:, None].expand(-1, lg.shape[1], -1, -1)  # (B, iters, P, L)
        ok = tgt >= 0
        ce = torch.logsumexp(lg, -1) - torch.gather(lg, -1, tgt.clamp_min(0)[..., None]).squeeze(-1)
        okf = ok.float()
        w = 0.5 ** torch.arange(L, device=lg.device, dtype=torch.float32)
        w = w / w.sum()
        per_step = (ce * okf).sum((0, 1, 2)) / okf.sum((0, 1, 2)).clamp_min(1)
        last, tl = lg[:, -1, 0, 1], tgt[:, -1, 0, 1]  # top line's move 2 (the reply) after the last repeat
        acc0 = ((last.argmax(-1) == tl).float() * (tl >= 0)).sum() / (tl >= 0).sum().clamp_min(1)
        return (per_step * w).sum(), acc0
    if mode == "heads":
        tgt = lines[:, 0, 1 : L + 1]  # (B, L)
        ok = tgt >= 0
    else:
        tgt = lines[:, :P, 1 : L + 1]  # (B, P, L)
        ok = (tgt >= 0) & (lines[:, :P, :L] >= 0)
    ce = torch.logsumexp(lg, -1) - torch.gather(lg, -1, tgt.clamp_min(0)[..., None]).squeeze(-1)
    hit = (lg.argmax(-1) == tgt).float()
    okf = ok.float()
    w = 0.5 ** torch.arange(L, device=lg.device, dtype=torch.float32)
    w = w / w.sum()
    dims = tuple(range(ce.dim() - 1))  # all but the step dim
    per_step = (ce * okf).sum(dims) / okf.sum(dims).clamp_min(1)
    acc0 = (hit * okf)[..., 0].sum() / okf[..., 0].sum().clamp_min(1)
    return (per_step * w).sum(), acc0


def diffusion_noise(lines, P, L, report=False):
    """Masked-diffusion noise for a batch: t ~ U(0, 1] per example (stratified over the batch, clamped at 1e-3);
    each line token with a move is shown (known) with probability 1 - t; tokens without a move (-1) are
    always masked and carry no loss. report=True (validation): t = 1, everything masked.
    Returns (known (B, P*L) bool, t (B,))."""
    B = lines.shape[0]
    tgt = lines[:, :P, :L].reshape(B, P * L)
    if report:
        return torch.zeros_like(tgt, dtype=torch.bool), torch.ones(B, device=lines.device)
    u = (torch.rand((), device=lines.device) + torch.arange(B, device=lines.device) / B) % 1.0
    t = (1.0 - u).clamp_min(1e-3)
    known = (torch.rand(B, P * L, device=lines.device) >= t[:, None]) & (tgt >= 0)
    return known, t


def diffusion_loss(lg, lines, known, t, L, P):
    """MDLM-style masked-diffusion loss: per example, the cross-entropy of the masked tokens that have a move,
    weighted 1/t, divided by the example's (step-weighted) token count, so its expectation over the masks
    is the weighted mean cross-entropy per token; averaged over examples with a line. Steps of a line are
    weighted 1, 1/2, 1/4 as in line_loss. lg: (B, P, L, 4096).
    Returns (loss, top-1 accuracy of the main line's move 2 (the reply) where it is masked)."""
    B = lg.shape[0]
    tgt = lines[:, :P, :L].reshape(B, P * L)
    lg = lg.reshape(B, P * L, -1)
    has = tgt >= 0
    masked = (has & ~known).float()
    ce = torch.logsumexp(lg, -1) - torch.gather(lg, -1, tgt.clamp_min(0)[..., None]).squeeze(-1)
    w = (0.5 ** torch.arange(L, device=lg.device, dtype=torch.float32)).repeat(P)[None]
    den = (has.float() * w).sum(1)
    per = (ce * masked * w).sum(1) / t / den.clamp_min(1e-6)
    ex = (den > 0).float()
    loss = (per * ex).sum() / ex.sum().clamp_min(1)
    rm = masked[:, 1] if L > 1 else masked[:, 0]
    r = 1 if L > 1 else 0
    acc = ((lg[:, r].argmax(-1) == tgt[:, r]).float() * rm).sum() / rm.sum().clamp_min(1)
    return loss, acc


def world_loss(wl, boards, lines, extra=None):
    """World model: cross-entropy of each square's piece after 1..K main-line moves, averaged over squares,
    valid plies and passes. wl: (B, passes, K, 64, 13). Targets come from pt.world.apply_moves on the main
    line (lines[:, 0]); a ply after a missing or illegal-looking move has no target. extra (dict), if given,
    receives per-ply numerators and denominators of the last pass's accuracy over all squares (wm_hit, wm_n)
    and over the squares that differ from the current board (wm_chg_hit, wm_chg_n)."""
    K = wl.shape[2]
    fut, ok = apply_moves(boards, lines[:, 0], K)  # (B, K, 64), (B, K)
    lp = F.log_softmax(wl.float(), -1)
    ce = -torch.gather(lp, -1, fut[:, None, ..., None].expand(-1, wl.shape[1], -1, -1, -1)).squeeze(-1)  # (B, R, K, 64)
    okf = ok.float()
    loss = (ce.mean((1, 3)) * okf).sum() / okf.sum().clamp_min(1)
    if extra is not None:
        with torch.no_grad():
            hit = wl[:, -1].argmax(-1) == fut  # (B, K, 64)
            chg = (fut != boards[:, None]) & ok[..., None]
            extra["wm_hit"] = (hit.float().sum(-1) * okf).sum(0)
            extra["wm_n"] = okf.sum(0) * 64
            extra["wm_chg_hit"] = (hit & chg).float().sum((0, 2))
            extra["wm_chg_n"] = chg.float().sum((0, 2))
    return loss


# Stockfish's win-rate model (src/uci.cpp, win_rate_params; github.com/official-stockfish/WDL_model): with
# material m = P + 3N + 3B + 5R + 9Q clamped to [17, 78] and scaled by 1/58, a(m), b(m) are these cubics,
# an eval reported as `cp` is the internal value v = cp * a / 100, W = sigmoid((v - a) / b) and
# L = sigmoid((-v - a) / b).
WDL_AS = (-142.72052667, 372.35176398, -340.71073572, 415.23490212)
WDL_BS = (5.93832785, 15.61267078, -30.57816876, 69.63866711)
MATERIAL = torch.tensor([0, 1, 3, 3, 5, 9, 0, 1, 3, 3, 5, 9, 0], dtype=torch.float32)  # by piece code (pawn.board)


def wdl_target(value, boards):
    """(B,) side-to-move win probability on Lichess's curve (prep.py), (B,64) piece codes -> (B,3) W/D/L.

    The expected score W + D/2 stays exactly the stored value, so the head's scale (and search tuned on it)
    is unchanged. Only the draw share comes from Stockfish's model, capped where the value leaves no room:
    D = min(D_sf, 2 min(value, 1 - value)), W = value - D/2, L = 1 - value - D/2. Stockfish's own W and L
    are calibrated to engine self-play at long time controls, far steeper than Lichess's curve."""
    wp = value.float().clamp(1e-4, 1 - 1e-4)
    cp = torch.log(wp / (1 - wp)) / 0.00368208  # inverse of pawn.board.cp_to_wp
    m = MATERIAL.to(boards.device)[boards].sum(-1).clamp(17, 78) / 58.0
    a = ((WDL_AS[0] * m + WDL_AS[1]) * m + WDL_AS[2]) * m + WDL_AS[3]
    b = ((WDL_BS[0] * m + WDL_BS[1]) * m + WDL_BS[2]) * m + WDL_BS[3]
    v = cp * a / 100
    d = (1 - torch.sigmoid((v - a) / b) - torch.sigmoid((-v - a) / b)).clamp_min(0)
    d = torch.minimum(d, 2 * torch.minimum(wp, 1 - wp))
    return torch.stack([wp - d / 2, d, 1 - wp - d / 2], -1)


def losses(model, boards, aux, moves, valid, probs, q, value, lines=None, mask=True, q_weight=0.0, line_weight=0.0,
           iters=None, bptt=0, report=False, extra=None, steps=None, commit_first=True):
    """Policy: soft cross-entropy against `probs` over the stored legal moves. mask=True normalises over
    legal moves only (validation always does: play masks illegal moves); False over all 4096 slots.
    iters, bptt: recurrent models (see Pawn.run_blocks). WDL models train the value head with cross-entropy
    against wdl_target; report=True (validation) returns the expected score's binary cross-entropy instead,
    the same metric scalar-value models report.
    World-model models (cfg.world_plies) with lines: extra (a dict) is required and receives the unweighted
    world loss under "world" (the caller weights it) and the accuracy counts of world_loss.
    "diffuse" models: training draws the noise (diffusion_noise) and runs one pass; report=True runs play-time
    inference instead (model.denoise, `steps` passes, default cfg.steps, and commit_first): policy, value and world metrics come
    from the last pass, the line loss and reply accuracy from the first, fully masked pass, and extra receives
    the main line's first-move agreement with the target's best move (line1_hit, line1_n)."""
    cfg = model.cfg
    use_lines = cfg.line_mode != "none" and lines is not None
    with_world = bool(cfg.world_plies) and use_lines
    assert extra is not None or not with_world, "world-model models need extra= for the world loss"
    kw = {"iters": iters, "bptt": bptt} if cfg.core else {}
    if cfg.wdl:
        kw["with_wdl"] = True
    if with_world:
        kw["with_world"] = True
    diffuse = cfg.line_mode == "diffuse" and use_lines
    if diffuse and report:
        d = model.denoise(boards, aux, steps, with_q=q_weight > 0, with_wdl=cfg.wdl, with_world=with_world,
                          commit_first=commit_first)
        out = d["out"] + (d["first_pass"],) + ((d["world"][:, None],) if with_world else ())
        shown, t_noise = diffusion_noise(lines, cfg.line_pvs, cfg.line_len, report=True)
        if extra is not None:
            l0 = torch.gather(d["line0"].float(), 1, moves).masked_fill(~valid, -1e9)
            has_p = probs.sum(-1) > 0
            extra["line1_hit"] = ((l0.argmax(-1) == probs.argmax(-1)) & has_p).float().sum()
            extra["line1_n"] = has_p.float().sum()
            # the first, fully masked pass's policy (= T 1): legal-move cross-entropy and best-move agreement, summed
            g1 = torch.gather(d["first_out"][0], 1, moves).masked_fill(~valid, -1e9)
            lp1 = g1 - torch.logsumexp(g1, -1, keepdim=True)
            extra["pol_T1"] = (-(probs * lp1).masked_fill(~valid, 0).sum(-1) * has_p).sum()
            extra["acc_T1"] = ((g1.argmax(-1) == probs.argmax(-1)) & has_p).float().sum()
    elif diffuse and getattr(cfg, "diff_clean_board", False):
        # Two passes: the noisy one (true moves partly shown) trains the line tokens only; policy, value (and the
        # world model) come from a pass with every line token masked, the state play starts from.
        shown, t_noise = diffusion_noise(lines, cfg.line_pvs, cfg.line_len)
        kw_n = {k: v for k, v in kw.items() if k != "with_world"}
        line_lg = model(boards, aux, lines=lines, known=shown, **kw_n)[-1]
        out = model(boards, aux, with_q=q_weight > 0, lines=lines, known=torch.zeros_like(shown), **kw)
        out = out[:-2] + (line_lg, out[-1]) if with_world else out[:-1] + (line_lg,)
    elif diffuse:
        shown, t_noise = diffusion_noise(lines, cfg.line_pvs, cfg.line_len)
        out = model(boards, aux, with_q=q_weight > 0, lines=lines, known=shown, **kw)
    else:
        out = model(boards, aux, with_q=q_weight > 0, lines=lines if use_lines else None, **kw)
    if with_world:
        extra["world"] = world_loss(out[-1], boards, lines, extra)
        out = out[:-1]
    pol, v = out[0], out[1]
    qi = 3 if cfg.wdl else 2  # index of the action-value logits
    g = torch.gather(pol, 1, moves).masked_fill(~valid, -1e9)
    lse = torch.logsumexp(g if mask else pol, dim=-1, keepdim=True)
    # Action-value-only rows (ChessBench train pairs) carry no policy target (probs all 0) and value NaN.
    has_p = (probs.sum(-1) > 0).float()
    np_ = has_p.sum().clamp_min(1)
    pl = (-(probs * (g - lse)).masked_fill(~valid, 0).sum(-1) * has_p).sum() / np_
    has_v = ~torch.isnan(value)
    if cfg.wdl and not report:
        t = wdl_target(value.nan_to_num(0.5), boards)
        vl = (-(t * F.log_softmax(out[2].float(), -1)).sum(-1) * has_v).sum() / has_v.sum().clamp_min(1)
    else:
        vl = (F.binary_cross_entropy_with_logits(v, value.nan_to_num(0.5), reduction="none") * has_v).sum() / has_v.sum().clamp_min(1)
    acc = ((g.argmax(-1) == probs.argmax(-1)).float() * has_p).sum() / np_
    ql = torch.zeros((), device=pol.device)
    if q_weight > 0:
        known = valid & ~torch.isnan(q)
        qg = torch.gather(out[qi], 1, moves)
        ql = F.binary_cross_entropy_with_logits(qg[known], q[known])
    ll = la = torch.zeros((), device=pol.device)
    if diffuse:
        ll, la = diffusion_loss(out[-1], lines, shown, t_noise, cfg.line_len, cfg.line_pvs)
        ll = ll * line_weight
    elif use_lines:
        ll, la = line_loss(out[-1], lines, cfg.line_mode, cfg.line_len, cfg.line_pvs)
        ll = ll * line_weight
    return pl, vl, acc, ql, ll, la


@torch.no_grad()
def newton_schulz(G, steps=5):
    """Batched (n, r, c) version of Muon's quintic Newton-Schulz orthogonalisation."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G
    tr = X.shape[-2] > X.shape[-1]
    if tr:
        X = X.mT
    X = X / (torch.linalg.matrix_norm(X, keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.mT if tr else X


class MuonAdamW:
    """MLX-equivalent Muon (momentum 0.95, Nesterov, no weight decay) + AdamW (no bias correction, no wd)."""

    def __init__(self, muon_params, adam_params, momentum=0.95, betas=(0.9, 0.999), eps=1e-8):
        self.muon, self.adam = list(muon_params), list(adam_params)
        self.mom, self.b1, self.b2, self.eps = momentum, betas[0], betas[1], eps
        self.mv = [torch.zeros_like(p) for p in self.muon]
        self.m = [torch.zeros_like(p) for p in self.adam]
        self.v = [torch.zeros_like(p) for p in self.adam]
        groups = {}
        for i, p in enumerate(self.muon):
            groups.setdefault(tuple(p.shape), []).append(i)
        self.groups = list(groups.items())

    def state(self):
        return {"mv": self.mv, "m": self.m, "v": self.v}

    def load(self, st):
        for k in ("mv", "m", "v"):
            for dst, src in zip(getattr(self, k), st[k]):
                dst.copy_(src)

    @torch.no_grad()
    def step(self, lr_muon, lr_adam):
        g = [p.grad for p in self.muon]
        torch._foreach_mul_(self.mv, self.mom)
        torch._foreach_add_(self.mv, g, alpha=1 - self.mom)
        upd = torch._foreach_add(torch._foreach_mul(g, 1 - self.mom), torch._foreach_mul(self.mv, self.mom))
        for shape, ids in self.groups:
            o = newton_schulz(torch.stack([upd[i] for i in ids]))
            scale = max(1.0, shape[0] / shape[1]) ** 0.5
            for k, i in enumerate(ids):
                self.muon[i].add_(o[k], alpha=-lr_muon * scale)
        g = [p.grad if p.grad is not None else torch.zeros_like(p) for p in self.adam]
        torch._foreach_mul_(self.m, self.b1)
        torch._foreach_add_(self.m, g, alpha=1 - self.b1)
        torch._foreach_mul_(self.v, self.b2)
        torch._foreach_addcmul_(self.v, g, g, value=1 - self.b2)
        den = torch._foreach_add(torch._foreach_sqrt(self.v), self.eps)
        torch._foreach_addcdiv_(self.adam, self.m, den, value=-lr_adam)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pawn1m")
    ap.add_argument("--train", nargs="+", default=["data/evals/train_*.npz"], help="shard globs (mixed uniformly)")
    ap.add_argument("--val", nargs="+", default=["data/evals/val.npz"])
    ap.add_argument("--positions", type=int, default=180_000_000, help="training samples seen")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--adam-lr", type=float, default=3e-3)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--wdl", action="store_true", help="win/draw/loss value head trained on Stockfish's win-rate model")
    ap.add_argument("--init", help="weights to start from (path without .safetensors)")
    ap.add_argument("--pad-heads", action="store_true", help="pad head dim to a multiple of 8 (speed only)")
    ap.add_argument("--q-weight", type=float, default=0.0, help=">0 adds the action-value head and its loss")
    ap.add_argument("--line-mode", default="none", choices=["none", "heads", "ar", "refine", "diffuse"],
                    help="line prediction: heads/ar training-only, refine (needs --core) and diffuse (plain stack) "
                         "also used at play time")
    ap.add_argument("--line-len", type=int, default=2, help="continuation moves predicted after the first")
    ap.add_argument("--line-pvs", type=int, default=1, help="multi-PV lines used as move tokens (ar, refine)")
    ap.add_argument("--rel-graph", default="none", choices=["none", "bias", "keys", "mask"], help="exact board relations in attention")
    ap.add_argument("--rel-mask", default="", help='hard-mask heads, e.g. "vis:2,xray:1" (with --rel-graph mask)')
    ap.add_argument("--rel-mask-layers", type=int, default=4, help="masks apply in the first N layers")
    ap.add_argument("--prelude", type=int, default=0, help="recurrent depth: layers before the core")
    ap.add_argument("--core", type=int, default=0, help="recurrent depth: shared layers repeated --iters times (0 = off)")
    ap.add_argument("--iters", type=int, default=1, help="core repeats at play time and in validation")
    ap.add_argument("--iters-train", default="", help='core repeats in training: "2" or a range "1-4" drawn per step')
    ap.add_argument("--bptt", type=int, default=0, help="backprop through only the last N repeats (0 = all)")
    ap.add_argument("--eval-iters", default="", help='final puzzles also at these repeat counts, e.g. "1,2,4,8"')
    ap.add_argument("--line-weight", type=float, default=0.5, help="weight of the line loss")
    ap.add_argument("--world-plies", type=int, default=0, help="world model: predict each square's piece after 1..N main-line moves (0 = off)")
    ap.add_argument("--world-weight", type=float, default=1.0, help="weight of the world-model loss")
    ap.add_argument("--steps", type=int, default=1, help="diffuse: denoising passes at play time and in validation")
    ap.add_argument("--diff-schedule", default="linear", choices=["linear", "cosine"], help="diffuse: unmasking schedule at play time")
    ap.add_argument("--diff-clean-board", action="store_true",
                    help="diffuse: train policy and value on a separate pass with every line token masked; the noisy "
                         "pass (true moves partly shown) trains only the line tokens")
    ap.add_argument("--eval-steps", default="", help='diffuse: final puzzles also at these step counts, e.g. "1,2,4,8"')
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--decay-frac", type=float, default=0.25)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--puzzles-every", type=int, default=10000)
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--no-gab", action="store_true")
    ap.add_argument("--mlp-mult", type=float, default=2.0)
    ap.add_argument("--gab-templates", type=int, default=16)
    ap.add_argument("--rel-bias", action="store_true")
    ap.add_argument("--legal-mask", action="store_true", help="normalise the training policy loss over legal moves only")
    ap.add_argument("--ema", type=float, default=0.998, help="EMA decay; final metrics are reported for raw and EMA weights")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--resident", type=int, default=24_000_000, help="max positions held on the GPU at once")
    ap.add_argument("--ckpt-every", type=int, default=0, help="steps between resumable checkpoints (0 = off)")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--teacher", help="distillation teacher weights (path without .safetensors); its policy over the legal moves is mixed into the target")
    ap.add_argument("--teacher-dir", help="precomputed teacher policies for the train shards (pt/teacher_label.py)")
    ap.add_argument("--kd-weight", type=float, default=0.5, help="share of the policy target taken from the teacher")
    ap.add_argument("--kd-temp", type=float, default=1.0, help="softmax temperature of the teacher's policy")
    ap.add_argument("--parent", help="run_id this run starts from (recorded in the registry; set with --init)")
    ap.add_argument("--no-save-puzzles", action="store_true", help="skip <name>.puzzles.npz (per-puzzle results)")
    args = ap.parse_args()
    from pt import runrecord

    manifest = {  # what the registry needs that the log doesn't carry; written to <name>.run.json at the end
        "batch": os.environ.get("PAWN_BATCH"), "commit": os.environ.get("PAWN_COMMIT"), "code_hash": runrecord.code_hash(),
        "instance_type": os.environ.get("PAWN_INSTANCE_TYPE"), "parent": args.parent,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
    }
    import pt.model as _pm
    _pm.PAD_HEADS = args.pad_heads
    global TEACHER_DIR
    TEACHER_DIR = args.teacher_dir

    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = Config(
        dim=args.dim, layers=args.layers, heads=args.heads, gab=not args.no_gab, mlp_mult=args.mlp_mult,
        gab_templates=args.gab_templates, rel_bias=args.rel_bias, q_head=args.q_weight > 0,
        line_mode=args.line_mode, line_len=args.line_len if args.line_mode != "none" else 0,
        line_pvs=args.line_pvs if args.line_mode in ("ar", "refine", "diffuse") else 1,
        rel_graph=args.rel_graph, rel_mask=args.rel_mask, rel_mask_layers=args.rel_mask_layers,
        prelude=args.prelude, core=args.core, iters=args.iters, wdl=args.wdl,
        world_plies=args.world_plies, steps=args.steps, diff_schedule=args.diff_schedule,
        diff_clean_board=args.diff_clean_board,
    )
    lo, _, hi = (args.iters_train or str(args.iters)).partition("-")
    iters_lo, iters_hi = int(lo), int(hi or lo)
    iters_rng = np.random.default_rng(args.seed + 7)
    model = Pawn(cfg).to(dev)
    if args.init:  # fine-tuning: start from saved weights (architecture flags must match); fresh optimizer
        from safetensors.torch import load_file

        model.load_state_dict({k: v.float() for k, v in load_file(args.init + ".safetensors").items()})
        print(f"initialised from {args.init}", flush=True)
    n_params = count_params(model)
    manifest.update(params_play=count_params(model, play_only=True),
                    device=torch.cuda.get_device_name() if dev.type == "cuda" else "cpu")
    print(f"{args.name}: {n_params:,} params ({count_params(model, play_only=True):,} at play) {asdict(cfg)} on {dev}", flush=True)

    paths = sorted(p for g in args.train for p in glob.glob(g))
    assert not args.world_plies or args.line_mode != "none", "the world model needs line data (--line-mode)"
    if args.line_mode != "none":  # a shard without lines would silently train without the line loss
        for p in paths + list(args.val):
            with np.load(p) as z:
                assert "lines" in z.files, f"{p} has no lines (re-run prep.py)"
    stream = ShardStream(paths, args.resident, dev, args.seed)
    vals = {os.path.basename(os.path.dirname(p)) + "/" + os.path.basename(p): load_shards([p], dev) for p in args.val}
    print(f"train {stream.total:,} positions from {len(paths)} shards; val {[(k, len(v['value'])) for k, v in vals.items()]}", flush=True)

    steps = args.positions // args.batch
    decay_start = int(steps * (1 - args.decay_frac))

    def lr_mult(it):  # it = optimizer steps already taken (MLX schedule indexing)
        if it < args.warmup:
            return it / args.warmup
        if it < decay_start:
            return 1.0
        return 1.0 - (it - decay_start) / (steps - decay_start)

    named = list(model.named_parameters())
    params = [p for _, p in named]
    # Muon for the blocks' Linear weights (the same set as "2-D block params" before relation tables existed).
    lin = {f"{mn}.weight" for mn, mod in model.named_modules() if isinstance(mod, torch.nn.Linear) and mn.startswith("blocks")}
    is_muon = lambda n, p: n in lin
    opt = MuonAdamW([p for n, p in named if is_muon(n, p)], [p for n, p in named if not is_muon(n, p)])
    ema = [p.detach().clone() for p in params]

    os.makedirs(args.out, exist_ok=True)
    ckpt_path = f"{args.out}/{args.name}.ckpt.pt"
    start = 0
    if os.path.exists(ckpt_path):
        st = torch.load(ckpt_path, map_location=dev)
        model.load_state_dict(st["model"])
        opt.load(st["opt"])
        for e, s in zip(ema, st["ema"]):
            e.copy_(s)
        start = st["it"]
        stream.rng = np.random.default_rng(args.seed + start)  # fresh data order after a resume
        iters_rng = np.random.default_rng(args.seed + 7 + start)
        print(f"resumed from step {start}", flush=True)

    def checkpoint(it):
        tmp = ckpt_path + ".tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state(), "ema": ema, "it": it}, tmp)
        os.replace(tmp, ckpt_path)

    teacher = None
    if args.teacher:
        from pt.model import load as load_model

        teacher = load_model(args.teacher, dev)
        for p_ in teacher.parameters():
            p_.requires_grad_(False)
        print(f"distilling from {args.teacher} ({count_params(teacher):,} params), weight {args.kd_weight}, temp {args.kd_temp}", flush=True)
        tfwd = teacher if args.no_compile or dev.type != "cuda" else torch.compile(teacher)

    def kd_mix(b):  # (boards, aux, moves, valid, probs, q, value, lines) -> probs mixed with the teacher's
        boards_, aux_, moves_, valid_, probs_ = b[:5]
        with torch.no_grad():
            tg = torch.gather(tfwd(boards_, aux_)[0].float(), 1, moves_).masked_fill(~valid_, -1e9) / args.kd_temp
            tp = torch.softmax(tg, -1).masked_fill(~valid_, 0)
        has_p = (probs_.sum(-1, keepdim=True) > 0).float()
        mixed = probs_ * (1 - args.kd_weight * has_p) + tp * args.kd_weight * has_p
        return (*b[:4], mixed, *b[5:])

    if args.iters_train:  # one graph per repeat count (a symbolic count breaks the core loop)
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
    fwd = model if args.no_compile or dev.type != "cuda" else torch.compile(model, dynamic=False if args.iters_train else None)

    @torch.no_grad()
    def evaluate():
        model.eval()
        res = {}
        for name, d in vals.items():
            n_val = len(d["value"])
            tot, n, ex = np.zeros(6), 0, {}
            for i in range(0, n_val, 2048):
                idx = torch.arange(i, min(i + 2048, n_val), device=dev)
                e = {}
                r = losses(model, *batch(d, idx), q_weight=args.q_weight, line_weight=1.0, report=True, extra=e)
                tot += np.array([float(x) for x in r]) * len(idx)
                n += len(idx)
                if "world" in e:
                    e["world"] = e["world"] * len(idx)
                for k, x in e.items():
                    ex[k] = ex.get(k, 0) + x.detach().double().cpu().numpy()
            res[name] = dict(zip(("pol", "value", "acc", "q", "line", "line_acc"), (tot / n).tolist()))
            if "world" in ex:  # world model: loss, per-ply accuracy on all squares and on the squares that change
                res[name]["world"] = float(ex["world"] / n)
                for k in range(cfg.world_plies):
                    res[name][f"wm_acc{k + 1}"] = float(ex["wm_hit"][k] / max(ex["wm_n"][k], 1))
                    res[name][f"wm_chg{k + 1}"] = float(ex["wm_chg_hit"][k] / max(ex["wm_chg_n"][k], 1))
            if "line1_n" in ex:  # diffuse: the main line's first move after cfg.steps passes vs the best move,
                # and the policy of the first (fully masked) pass, i.e. at T = 1
                res[name]["line1_acc"] = float(ex["line1_hit"] / max(ex["line1_n"], 1))
                res[name]["pol_T1"] = float(ex["pol_T1"] / max(ex["line1_n"], 1))
                res[name]["acc_T1"] = float(ex["acc_T1"] / max(ex["line1_n"], 1))
        model.train()
        return res

    per_puzzle = {}

    def puzzles(rec, keep=None):
        pp = {} if keep is not None else None
        rec["puzzles"], rec["puzzle_bands"] = puzzle_accuracy(Engine(model), args.puzzles, per_puzzle=pp)
        if keep is not None:
            per_puzzle["ids"], per_puzzle["ratings"], per_puzzle[keep] = pp["ids"], pp["ratings"], pp["solved"]
            for r in filter(None, args.eval_iters.split(",")):  # test-time repeats (recurrent models)
                pr = {}
                acc, bands = puzzle_accuracy(Engine(model, iters=int(r)), args.puzzles, per_puzzle=pr)
                rec.setdefault("puzzles_iters", {})[r] = {"puzzles": acc, "puzzle_bands": bands}
                per_puzzle[f"{keep}_iters{r}"] = pr["solved"]
            for r in filter(None, args.eval_steps.split(",")):  # denoising steps (diffuse models): policy and line token
                pr, pl_ = {}, {}
                acc, bands = puzzle_accuracy(Engine(model, steps=int(r)), args.puzzles, per_puzzle=pr)
                acc_l, bands_l = puzzle_accuracy(Engine(model, steps=int(r), use_line=True), args.puzzles, per_puzzle=pl_)
                rec.setdefault("puzzles_steps", {})[r] = {"puzzles": acc, "puzzle_bands": bands,
                                                          "puzzles_line": acc_l, "puzzle_bands_line": bands_l}
                per_puzzle[f"{keep}_steps{r}"] = pr["solved"]
                per_puzzle[f"{keep}_steps{r}_line"] = pl_["solved"]
        if cfg.q_head:
            rec["puzzles_q"], rec["puzzle_bands_q"] = puzzle_accuracy(Engine(model, use_q=True), args.puzzles)

    def swap_ema():
        with torch.no_grad():
            for p, e in zip(params, ema):
                tmp = p.detach().clone()
                p.copy_(e)
                e.copy_(tmp)

    log = open(f"{args.out}/{args.name}.log.jsonl", "a")
    log.write(json.dumps({"config": vars(args), "params": n_params, "train_positions": stream.total, "start": start}) + "\n")
    groups = stream.groups()
    data, n_res = next(groups)
    gen = torch.Generator(device=dev).manual_seed(args.seed + start)
    perm, pos = torch.randperm(n_res, device=dev, generator=gen), 0
    run, r = torch.zeros(7, device=dev), [0.0] * 7
    model.train()
    t0, t_last = time.time(), start
    for it in range(start + 1, steps + 1):
        if pos + args.batch > n_res:
            del data
            data, n_res = next(groups)
            perm, pos = torch.randperm(n_res, device=dev, generator=gen), 0
        idx = perm[pos : pos + args.batch]
        pos += args.batch
        r_it = int(iters_rng.integers(iters_lo, iters_hi + 1)) if cfg.core else None
        bt = batch(data, idx)
        if teacher is not None:
            bt = kd_mix(bt)
        elif "tprobs" in data:
            probs_, tp = bt[4], data["tprobs"][idx].float()
            has_p = (probs_.sum(-1, keepdim=True) > 0).float()
            bt = (*bt[:4], probs_ * (1 - args.kd_weight * has_p) + tp * args.kd_weight * has_p, *bt[5:])
        ex = {}
        pl, vl, acc, ql, ll, la = losses(fwd, *bt, mask=args.legal_mask, q_weight=args.q_weight,
                                         line_weight=args.line_weight, iters=r_it, bptt=args.bptt, extra=ex)
        wl = ex.get("world", torch.zeros((), device=dev))
        for p in params:
            p.grad = None
        (pl + args.value_weight * vl + args.q_weight * ql + ll + args.world_weight * wl).backward()
        m = lr_mult(it - 1)
        opt.step(args.muon_lr * m, args.adam_lr * m)
        with torch.no_grad():
            torch._foreach_lerp_(ema, [p.detach() for p in params], 1 - args.ema)
        run += torch.stack([pl.detach(), vl.detach(), acc.detach(), ql.detach(), ll.detach(), la.detach(), wl.detach()])
        if it % 200 == 0:
            el = time.time() - t0
            r = (run / 200).tolist()
            run.zero_()
            rate = (it - t_last) * args.batch / el
            print(f"step {it}/{steps} pol {r[0]:.3f} val {r[1]:.4f} acc {r[2]:.3f} q {r[3]:.4f} line {r[4]:.3f} reply-acc {r[5]:.3f} "
                  + (f"world {r[6]:.4f} " if cfg.world_plies else "") +
                  f"{rate:.0f} pos/s eta {(steps - it) * args.batch / rate / 60:.0f}m", flush=True)
        if args.ckpt_every and it % args.ckpt_every == 0 and it < steps:
            checkpoint(it)
        if it % args.eval_every == 0 or it == steps:
            el = time.time() - t0
            rec = {"step": it, "seen": it * args.batch, "val": evaluate(), "train": r,
                   "pos_per_s": (it - t_last) * args.batch / el, "elapsed_s": el}
            final = it == steps and not args.no_save_puzzles
            if it % args.puzzles_every == 0 or it == steps:
                save(model, f"{args.out}/{args.name}")
                puzzles(rec, "solved" if final else None)
            if it == steps:
                swap_ema()
                rec["ema"] = {"val": evaluate()}
                puzzles(rec["ema"], "solved_ema" if final else None)
                save(model, f"{args.out}/{args.name}_ema")
                swap_ema()
            print("EVAL", json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
    log.close()
    if per_puzzle:
        np.savez_compressed(f"{args.out}/{args.name}.puzzles.npz", **per_puzzle)
    try:  # never let bookkeeping fail a finished run
        manifest["data_fingerprints"] = runrecord.local_fingerprints(vars(args))
        runrecord.write_on_box(args.out, args.name, manifest)
    except Exception as e:
        print("run record failed:", e, flush=True)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)


if __name__ == "__main__":
    main()
