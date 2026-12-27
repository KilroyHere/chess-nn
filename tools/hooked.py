"""One hookable forward pass for interpretability work on Pawn checkpoints (9M n9_full_ema, 1M l1long_d14_ema).

    from tools.hooked import Hooked
    hk = Hooked("weights/n9_full_ema")
    out = hk.run(boards, aux, keep=("resid", "attn", "heads"))   # out.pol (B,4096), out.val (B,) expected-score logit

Re-implements pt/model.py Block.forward block by block (plain stacks only: no GAB, no recurrence, no line
tokens) and is checked against it by `python -m tools.hooked` (max |logit diff| printed). Everything runs in
float32: the residual stream reaches ~1e6 in the 9M model, past float16's range.

Interventions (all optional, combinable):
  head_patch   {(layer, head): tensor (H_D,) or (B,64,H_D) or "zero"}  replaces a head's output (before proj).
               Mean ablation = pass the head's mean output (see Hooked.head_means).
  resid_patch  {(layer, "pre"|"mid"|"post"): fn(x) -> x}  edits the residual stream: "pre" before layer
               `layer`'s attention, "mid" between its attention and MLP, "post" after its MLP. Layer 0-based;
               ("emb" is the same as (0, "pre")).
  no_pos       set of 0-based layers without the 15x15 position table (or True for all)
  no_rel       set of 0-based layers without the relation input (or True for all)
  attn_patch   {(layer, head): tensor (B,64,64)}  replaces attention probabilities (after softmax)
  mlp_patch    {layer: tensor (D,) or (B,64,D) or "zero" or fn(out) -> out}  replaces / edits an MLP's output
               (what it adds to the residual). keep "mlp_out" stores the outputs.
  attn_out_patch  same for a layer's whole attention output (after proj). keep "attn_out" stores them.
  track_grad   make the embedding a grad-tracking leaf and keep .grad on every head output (out.heads[l]),
               attention output and MLP output after backward (attribution patching). Implies keeping them.
  rel_boards   (B,64) boards to compute the relation input from instead of `boards` (e.g. the clean board of a
               minimal pair, to tell what arrives through the told relations from what the residual carries)
Layers are 0-based in code; write-ups say "L1".."L13" for 0..12.
"""

from dataclasses import dataclass, field

import chess
import numpy as np
import torch
import torch.nn.functional as F

from pt.model import REL_IDX, load
from pt.relations import relations

PIECE_SYM = ".PNBRQKpnbrqk"  # id -> FEN letter in the side-to-move frame (own = upper case)
PIECE_VAL = torch.tensor([0, 1, 3, 3, 5, 9, 0, -1, -3, -3, -5, -9, 0], dtype=torch.float32)  # own - opponent


@dataclass
class Out:
    pol: torch.Tensor  # (B, 4096) policy logits, from-square * 64 + to-square, side-to-move frame
    val: torch.Tensor  # (B,) value logit (expected-score logit for WDL models, win-prob logit otherwise)
    resid: dict = field(default_factory=dict)  # (layer, stage) -> (B, 64, D); ("emb") is the embedding
    attn: dict = field(default_factory=dict)  # layer -> (B, H, 64, 64) attention probabilities
    parts: dict = field(default_factory=dict)  # layer -> {"content","pos","rel"} (B,H,64,64) attention logits
    heads: dict = field(default_factory=dict)  # layer -> (B, H, 64, H_D) head outputs before proj
    mlp: dict = field(default_factory=dict)  # layer -> (B, 64, hidden) MLP activations silu(g)*u
    mlp_out: dict = field(default_factory=dict)  # layer -> (B, 64, D) what the MLP adds to the residual
    attn_out: dict = field(default_factory=dict)  # layer -> (B, 64, D) what the attention adds (after proj)


class Hooked:
    def __init__(self, path, device="cpu"):
        self.m = load(path, device).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        c = self.m.cfg
        assert not c.gab and not c.core and c.line_mode == "none", "plain keys/rel_bias stacks only"
        self.cfg, self.L, self.H, self.D = c, c.layers, c.heads, c.dim
        self.HD = self.D // self.H
        self.geom = (self.m.g_orth, self.m.g_diag, self.m.g_knight, self.m.g_king, self.m.g_pup, self.m.g_pdown,
                     self.m.g_between) if c.rel_graph != "none" else None
        self.name = path

    # ------------------------------------------------------------------ forward
    def run(self, boards, aux, keep=(), head_patch=None, resid_patch=None, no_pos=None, no_rel=None, attn_patch=None, rel_boards=None, mlp_patch=None, attn_out_patch=None, track_grad=False):
        m, H, HD, D = self.m, self.H, self.HD, self.D
        B = boards.shape[0]
        head_patch, resid_patch, attn_patch = head_patch or {}, resid_patch or {}, attn_patch or {}
        mlp_patch, attn_out_patch = mlp_patch or {}, attn_out_patch or {}

        def _apply(t, out_):
            if callable(t):
                return t(out_)
            if isinstance(t, str):
                return torch.zeros_like(out_)
            return t.expand_as(out_)
        allL = set(range(self.L))
        no_pos = allL if no_pos is True else (no_pos or set())
        no_rel = allL if no_rel is True else (no_rel or set())
        o = Out(None, None)
        x = m.piece(boards) + m.square
        x = x + (m.castle(aux[:, 0]) + m.ep(aux[:, 1]))[:, None]
        if track_grad:
            x = x.detach().requires_grad_(True)
            keep = tuple(keep) + ("heads", "attn_out", "mlp_out")
        rel = relations(boards if rel_boards is None else rel_boards, self.geom).float() if self.geom is not None else None
        if "emb" in resid_patch:
            x = resid_patch["emb"](x)
        if "resid" in keep:
            o.resid["emb"] = x
        for li, b in enumerate(m.blocks):
            if (li, "pre") in resid_patch:
                x = resid_patch[(li, "pre")](x)
            y = b.n1(x)
            q, k, v = b.qkv(y).reshape(B, 64, 3, H, HD).permute(2, 0, 3, 1, 4)
            q, k = b.qn(q), b.kn(k)
            content = q @ k.transpose(-1, -2) * HD**-0.5
            s = content
            pos = rg = None
            if b.rel is not None and li not in no_pos:
                pos = b.rel.reshape(H, 225)[:, REL_IDX].reshape(1, H, 64, 64)
                s = s + pos
            if b.rk is not None and li not in no_rel:
                rg = b.rel_graph_bias(q, rel)
                s = s + rg
            p = torch.softmax(s, -1)
            if attn_patch:
                p = p.clone()
                for (pl, ph), t in attn_patch.items():
                    if pl == li:
                        p[:, ph] = t
            if "parts" in keep:
                o.parts[li] = {"content": content, "pos": pos if pos is not None else torch.zeros_like(content),
                               "rel": rg if rg is not None else torch.zeros_like(content)}
            if "attn" in keep:
                o.attn[li] = p
            a = p @ v  # (B, H, 64, HD)
            hp = [(h, t) for (pl, h), t in head_patch.items() if pl == li]
            if hp:
                a = a.clone()
                for h, t in hp:
                    a[:, h] = 0.0 if isinstance(t, str) else (t(a[:, h]) if callable(t) else t)
            if track_grad:
                a.retain_grad()
            if "heads" in keep:
                o.heads[li] = a
            ao = b.proj(a.transpose(1, 2).reshape(B, 64, D))
            if li in attn_out_patch:
                ao = _apply(attn_out_patch[li], ao)
            if track_grad:
                ao.retain_grad()
            if "attn_out" in keep:
                o.attn_out[li] = ao
            x = x + ao
            if (li, "mid") in resid_patch:
                x = resid_patch[(li, "mid")](x)
            if "resid" in keep:
                o.resid[(li, "mid")] = x
            g, u = b.up(b.n2(x)).chunk(2, dim=-1)
            hmid = F.silu(g) * u
            if "mlp" in keep:
                o.mlp[li] = hmid
            mo = b.down(hmid)
            if li in mlp_patch:
                mo = _apply(mlp_patch[li], mo)
            if track_grad:
                mo.retain_grad()
            if "mlp_out" in keep:
                o.mlp_out[li] = mo
            x = x + mo
            if (li, "post") in resid_patch:
                x = resid_patch[(li, "post")](x)
            if "resid" in keep:
                o.resid[(li, "post")] = x
        o.pol, o.val = self.heads_out(x)
        return o

    def heads_out(self, x):
        """Final norm + policy and value heads on a residual stream (B, 64, D) -> (policy (B,4096), value (B,))."""
        m, c = self.m, self.cfg
        xn = m.norm(x)
        B = x.shape[0]
        pol = (m.pq(xn) @ m.pk(xn).transpose(1, 2) * c.policy_dim**-0.5).reshape(B, -1)
        v = F.gelu(m.v2(F.gelu(m.v1(xn)).reshape(B, -1)))
        vo = m.v3(v)
        if getattr(c, "wdl", False):
            lp = torch.log_softmax(vo, -1)  # W, D, L
            half = lp[:, 1] - np.log(2.0)
            val = torch.logaddexp(lp[:, 0], half) - torch.logaddexp(lp[:, 2], half)
        else:
            val = vo.squeeze(-1)
        return pol, val

    def value_from_normed(self, xn):
        """Value logit from already-normed square vectors (B, 64, D) (after the final RMSNorm)."""
        m, c = self.m, self.cfg
        B = xn.shape[0]
        vo = m.v3(F.gelu(m.v2(F.gelu(m.v1(xn)).reshape(B, -1))))
        if getattr(c, "wdl", False):
            lp = torch.log_softmax(vo, -1)
            half = lp[:, 1] - np.log(2.0)
            return torch.logaddexp(lp[:, 0], half) - torch.logaddexp(lp[:, 2], half)
        return vo.squeeze(-1)

    def policy_from(self, x):
        return self.heads_out(x)[0]

    def batched(self, boards, aux, bs=256, **kw):
        """run() in chunks; returns concatenated policy and value (no kept tensors)."""
        pols, vals = [], []
        with torch.no_grad():
            for i in range(0, len(boards), bs):
                patch = kw.get("head_patch")
                kk = dict(kw)
                if patch:  # slice per-position patches
                    kk["head_patch"] = {k: (t[i:i + bs] if torch.is_tensor(t) and t.dim() == 3 else t) for k, t in patch.items()}
                o = self.run(boards[i:i + bs], aux[i:i + bs], **kk)
                pols.append(o.pol)
                vals.append(o.val)
        return torch.cat(pols), torch.cat(vals)

    def head_means(self, boards, aux, bs=256):
        """Mean output of every head over positions and squares: {(layer, head): (H_D,)}."""
        acc = torch.zeros(self.L, self.H, self.HD)
        n = 0
        with torch.no_grad():
            for i in range(0, len(boards), bs):
                o = self.run(boards[i:i + bs], aux[i:i + bs], keep=("heads",))
                for li in range(self.L):
                    acc[li] += o.heads[li].sum((0, 2)) / 64
                n += len(boards[i:i + bs])
        acc /= n
        return {(li, h): acc[li, h] for li in range(self.L) for h in range(self.H)}

    def head_write(self, li, h, a):
        """What head (li, h) adds to the residual stream given its output a (..., 64, H_D) -> (..., 64, D)."""
        W = self.m.blocks[li].proj.weight[:, h * self.HD:(h + 1) * self.HD]  # (D, HD)
        return a @ W.T

    def move_logit_grad(self, x, moves):
        """Gradient of each position's chosen move logit w.r.t. the final residual x (B,64,D); moves (B,)."""
        x = x.detach().requires_grad_(True)
        pol = self.policy_from(x)
        pol.gather(1, moves[:, None]).sum().backward()
        return x.grad


# ---------------------------------------------------------------------- data helpers
def to_fen(board, aux):
    """Encoded board (64 ids, side-to-move frame) + aux (castle bits, ep file) -> FEN with White to move.
    The position is the colour-mirrored equivalent when Black was to move; moves keep the same indices."""
    rows = []
    for r in range(7, -1, -1):
        s, e = "", 0
        for f in range(8):
            p = int(board[r * 8 + f])
            if p == 0:
                e += 1
            else:
                s += (str(e) if e else "") + PIECE_SYM[p]
                e = 0
        rows.append(s + (str(e) if e else ""))
    c = int(aux[0])
    cs = "".join(ch for bit, ch in ((1, "K"), (2, "Q"), (4, "k"), (8, "q")) if c & bit) or "-"
    ep = "-" if int(aux[1]) == 0 else "abcdefgh"[int(aux[1]) - 1] + "6"
    return f"{'/'.join(rows)} w {cs} {ep} 0 1"


def board_of(board, aux):
    b = chess.Board(to_fen(board, aux))
    if b.ep_square is not None and not b.has_legal_en_passant():
        b.ep_square = None
    return b


def idx_of(move: chess.Move) -> int:
    return move.from_square * 64 + move.to_square


def uci_of(i: int) -> str:
    return chess.square_name(i // 64) + chess.square_name(i % 64)


class Val:
    """The Lichess validation file (data/lichess/val.npz): side-to-move frame boards with Stockfish's move
    distribution (probs, over the stored legal-move slots `moves`) and per-move win probability q."""

    def __init__(self, path="data/lichess/val.npz"):
        d = np.load(path)
        self.boards = d["boards"].astype(np.int64)
        self.aux = d["aux"].astype(np.int64)
        self.moves = d["moves"].astype(np.int64)  # 65535 = empty slot
        self.probs = d["probs"].astype(np.float32)
        self.q = d["q"].astype(np.float32)
        self.value = d["value"].astype(np.float32)

    def __len__(self):
        return len(self.value)

    def tensors(self, rows):
        return torch.tensor(self.boards[rows]), torch.tensor(self.aux[rows])

    def legal(self, i):
        mv = self.moves[i]
        return mv[mv < 4096]

    def best(self, i):
        return int(self.moves[i][int(np.argmax(self.probs[i]))])

    def masks(self, rows):
        """(len, 4096) legal mask and Stockfish target distribution."""
        mask = torch.zeros(len(rows), 4096, dtype=torch.bool)
        tgt = torch.zeros(len(rows), 4096)
        for r, i in enumerate(rows):
            lg = self.legal(i)
            mask[r, lg] = True
            pr = torch.tensor(self.probs[i][: len(lg)])
            tgt[r, lg] = pr / pr.sum().clamp_min(1e-9)
        return mask, tgt


def score(pol, mask, tgt):
    """Agreement of the policy argmax with the target's argmax, and cross-entropy to the target."""
    lp = torch.log_softmax(pol.masked_fill(~mask, float("-inf")), -1)
    agree = float((lp.argmax(1) == tgt.argmax(1)).float().mean())
    ce = float(-(tgt * lp.masked_fill(~mask, 0)).sum(1).mean())
    return agree, ce


def puzzle_split(pid):
    """Fixed split of DeepMind's puzzles by a hash of the Lichess PuzzleId: 'dev' or 'test', about half each."""
    import hashlib
    return "dev" if int(hashlib.sha1(pid.encode()).hexdigest(), 16) % 2 == 0 else "test"


def splits(n_total, seed=2026):
    """Fixed held-out splits of the validation file shared by every Phase A/B experiment:
    'dev' 20,000 rows (fitting probes, lenses, dictionaries), 'test' 10,000 (held-out scoring), 'reserve' the
    rest (untouched until Phase B). Deterministic from the seed."""
    perm = np.random.default_rng(seed).permutation(n_total)
    return {"dev": np.sort(perm[:20000]), "test": np.sort(perm[20000:30000]), "reserve": np.sort(perm[30000:])}


if __name__ == "__main__":  # parity check against pt/model.py and a speed reading
    import sys
    import time

    v = Val()
    rows = np.arange(512)
    b, a = v.tensors(rows)
    for path in sys.argv[1:] or ["weights/n9_full_ema", "weights/l1long_d14_ema"]:
        hk = Hooked(path)
        with torch.no_grad():
            t = time.time()
            ref = hk.m(b, a)
            t1 = time.time() - t
            o = hk.run(b, a)
        print(f"{path}: max |policy diff| {float((ref[0] - o.pol).abs().max()):.2e}, max |value diff| "
              f"{float((ref[1] - o.val).abs().max()):.2e}; {len(rows) / t1:.0f} positions/s on this CPU")
        bd = board_of(v.boards[0], v.aux[0])
        assert set(idx_of(mv) for mv in bd.legal_moves if not mv.promotion or mv.promotion == chess.QUEEN) == set(v.legal(0).tolist()), "FEN round trip"
    print("ok")
