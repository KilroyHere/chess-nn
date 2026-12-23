"""The chess-nn model in PyTorch.

Started as a port of Pawn's MLX model by Deven Joshi (https://github.com/d3xvn/pawn, MIT): 64 square
tokens, GAB attention bias, SwiGLU, bilinear policy head. Parameter names still match that model.
Everything else here (relation-bias graphs, recurrence and line refinement, q and WDL heads) was
added for this project.
"""

import json
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from pawn.board import N_CASTLE, N_EP, N_PIECE
from pt.relations import GROUPS as REL_GROUPS
from pt.relations import R as N_REL
from pt.relations import geometry as rel_geometry
from pt.relations import relations


@dataclass
class Config:
    dim: int = 96
    layers: int = 8
    heads: int = 4
    mlp_mult: float = 2.0
    gab: bool = True
    gab_pool: int = 4
    gab_hidden: int = 32
    gab_templates: int = 16
    policy_dim: int = 32
    value_dim: int = 8
    rel_bias: bool = False  # static 2D relative-offset attention bias (15x15 per head per layer)
    q_head: bool = False  # second from/to bilinear head: per-move win-probability logits (action values)
    # Training-only line prediction (Stockfish's continuation after the move); unused at play time.
    #   "heads": line_len extra from/to heads predict moves 2..line_len+1 of the top line from the root.
    #   "ar": line_len move tokens per line, each embedding a line move and predicting the next one,
    #         attending to the squares and to earlier moves of its own line (squares never see them).
    #   "refine": used at play time too. line_pvs * line_len line tokens (moves 1..line_len of each PV)
    #         start blank, are read out after every recurrent iteration and fed back as the expected
    #         move embedding; squares and lines see each other. Needs core > 0.
    #   "diffuse": used at play time too. The same line tokens on a plain stack (core = 0), trained as masked
    #         (absorbing-state) discrete diffusion: each token shows its move (from + to embeddings) or a mask
    #         embedding; play starts fully masked and unmasks over `steps` full passes (Pawn.denoise).
    line_mode: str = "none"
    line_len: int = 0
    line_pvs: int = 1  # "ar"/"refine": how many multi-PV lines per position become move tokens
    # Exact board relations (pt/relations.py) in the square-to-square attention:
    #   "bias": learned (heads, R) bias per layer, zero at init; "keys": query-dependent q . e(head, relation);
    #   "mask": hard masks in the first rel_mask_layers layers, e.g. "vis:2,xray:1" = heads 0-1 attend only to
    #   visible squares, head 2 only to x-ray squares (the square itself is always allowed).
    rel_graph: str = "none"
    rel_mask: str = ""
    rel_mask_layers: int = 4
    # Recurrent depth: layers = prelude + core + coda. The core's blocks run `iters` times with shared
    # weights; before each repeat the prelude output is added back through a per-channel gate (zero at
    # init), so iters=1 is exactly the plain model. core=0: plain stack.
    prelude: int = 0
    core: int = 0
    iters: int = 1
    # Value head as win/draw/loss logits (3) instead of one win-probability logit. The forward pass still
    # returns the expected-score logit, logit(W + D/2), so play and search code need no change.
    wdl: bool = False
    # World model (training-only auxiliary head): every square token predicts its piece (13 classes, root frame)
    # after 1..world_plies moves of the main line (pt/world.py). Refine models predict after every repeat.
    world_plies: int = 0
    # "diffuse" models at play time: denoising passes, and how many tokens stay masked before pass s of T
    # ("linear": m (1 - s/T); "cosine": m cos(pi s / 2T)), rounded half up.
    steps: int = 1
    diff_schedule: str = "linear"
    # Training only (diffuse): policy and value learn from a second pass with every line token masked, so they
    # never see the true future moves that the noisy pass shows (DIFF20 found that showing them hurts play).
    diff_clean_board: bool = False


_r, _c = torch.arange(64) // 8, torch.arange(64) % 8
PAD_HEADS = False  # speed only (see Block.forward); set by train.py --pad-heads
REL_IDX = ((_r[None] - _r[:, None] + 7) * 15 + (_c[None] - _c[:, None] + 7)).reshape(-1)


def _embedding(n, d):
    e = nn.Embedding(n, d)
    nn.init.normal_(e.weight, std=d**-0.5)  # MLX's Embedding init
    return e


class GAB(nn.Module):
    """Board-conditioned attention bias: per-layer mixing weights over a shared template bank."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.compress = nn.Linear(64 * cfg.gab_pool, cfg.gab_hidden)
        self.norm1 = nn.LayerNorm(cfg.gab_hidden)
        self.mix = nn.Linear(cfg.gab_hidden, cfg.heads * cfg.gab_templates)
        self.norm2 = nn.LayerNorm(cfg.gab_templates)

    def forward(self, x, templates):
        B, c = x.shape[0], self.cfg
        z = x.reshape(B, 64, c.gab_pool, -1).mean(-1).reshape(B, -1)
        z = self.norm1(F.gelu(self.compress(z)))
        z = self.norm2(F.gelu(self.mix(z)).reshape(B, c.heads, c.gab_templates))
        return templates(z).reshape(B, c.heads, 64, 64)


class Block(nn.Module):
    def __init__(self, cfg: Config, idx: int = 0):
        super().__init__()
        d, h = cfg.dim, cfg.heads
        self.h = h
        self.cfg = cfg
        self.rg = nn.Parameter(torch.zeros(h, N_REL)) if cfg.rel_graph == "bias" else None
        self.rk = nn.Parameter(torch.zeros(h, N_REL, d // h)) if cfg.rel_graph == "keys" else None
        # hard masks: list of (head, relation ids) for this layer
        self.rmask = []
        if cfg.rel_graph == "mask" and idx < cfg.rel_mask_layers:
            k = 0
            for part in filter(None, cfg.rel_mask.split(",")):
                g, n = part.split(":")
                for _ in range(int(n)):
                    self.rmask.append((k, REL_GROUPS[g]))
                    k += 1
            assert k <= h, f"rel_mask asks for {k} heads, the model has {h}"
        self.n1 = nn.RMSNorm(d, eps=1e-5)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qn = nn.RMSNorm(d // h, eps=1e-5)
        self.kn = nn.RMSNorm(d // h, eps=1e-5)
        self.proj = nn.Linear(d, d, bias=False)
        self.gab = GAB(cfg) if cfg.gab else None
        self.rel = nn.Parameter(torch.zeros(h, 15, 15)) if cfg.rel_bias else None
        self.n2 = nn.RMSNorm(d, eps=1e-5)
        hid = int(cfg.mlp_mult * d)
        self.up = nn.Linear(d, 2 * hid, bias=False)
        self.down = nn.Linear(hid, d, bias=False)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.down.weight)

    def rel_graph_bias(self, q, rel):
        """(B, h, 64, 64) bias from the exact relations rel: (B, R, 64, 64) in q's dtype."""
        if self.rg is not None:
            return torch.einsum("brij,hr->bhij", rel, self.rg.to(rel.dtype))
        if self.rk is not None:
            hd = q.shape[-1]
            qe = q[:, :, :64] @ self.rk.to(q.dtype).transpose(-1, -2)  # (B, h, 64, R)
            # sum_r qe[b,h,i,r] rel[b,r,i,j] as one batched matmul per query square
            out = qe.permute(0, 2, 1, 3) @ rel.permute(0, 2, 1, 3)  # (B, 64, h, 64)
            return out.permute(0, 2, 1, 3) * hd**-0.5
        B = rel.shape[0]
        m = rel.new_zeros(B, self.h, 64, 64)
        eye = torch.eye(64, dtype=torch.bool, device=rel.device)
        for head, ids in self.rmask:
            allow = rel[:, list(ids)].bool().any(1) | eye
            m[:, head] = (~allow).to(m.dtype) * -1e4
        return m

    def forward(self, x, templates, struct=None, rel=None):
        """struct: (T, T) additive mask (0 / -inf) when x carries move tokens after the 64 squares.
        rel: (B, R, 64, 64) exact relations when cfg.rel_graph is set."""
        B, T, D = x.shape
        y = self.n1(x)
        q, k, v = self.qkv(y).reshape(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = self.qn(q), self.kn(k)
        bias = self.gab(y[:, :64], templates) if self.gab is not None else None
        if self.rel is not None:
            rel_b = self.rel.reshape(self.h, 225)[:, REL_IDX.to(x.device)].reshape(1, self.h, 64, 64)
            bias = rel_b if bias is None else bias + rel_b
        if rel is not None and (self.rg is not None or self.rk is not None or self.rmask):
            gb = self.rel_graph_bias(q, rel)
            bias = gb if bias is None else bias + gb
        if struct is not None:
            sq = F.pad(bias, (0, T - 64, 0, T - 64)) if bias is not None else 0
            bias = struct + sq
        if bias is not None:
            bias = bias.to(q.dtype)
        hd = D // self.h
        if PAD_HEADS and hd % 8:
            # Zero-pad the head dim to a multiple of 8 so SDPA can use its fused kernels; same result.
            p = 8 - hd % 8
            q, k, v = (F.pad(t, (0, p)) for t in (q, k, v))
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=hd ** -0.5)[..., :hd]
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        g, u = self.up(self.n2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u)


class Pawn(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.piece = _embedding(N_PIECE, d)
        self.square = nn.Parameter(torch.randn(64, d) * 0.02)
        self.castle = _embedding(N_CASTLE, d)
        self.ep = _embedding(N_EP, d)
        if cfg.gab:
            self.templates = nn.Linear(cfg.gab_templates, 64 * 64)
            nn.init.normal_(self.templates.weight, std=0.02)
            nn.init.zeros_(self.templates.bias)
        else:
            self.templates = None
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.layers))
        if cfg.core:
            assert cfg.prelude + cfg.core <= cfg.layers, "prelude + core must fit in layers"
            self.inject = nn.Parameter(torch.zeros(d))  # gate on the prelude output re-added before each repeat
        if cfg.rel_graph != "none":
            for n, t in zip(("g_orth", "g_diag", "g_knight", "g_king", "g_pup", "g_pdown", "g_between"), rel_geometry()):
                self.register_buffer(n, t, persistent=False)
        self.norm = nn.RMSNorm(d, eps=1e-5)
        self.pq = nn.Linear(d, cfg.policy_dim)
        self.pk = nn.Linear(d, cfg.policy_dim)
        self.v1 = nn.Linear(d, cfg.value_dim)
        self.v2 = nn.Linear(64 * cfg.value_dim, 64)
        self.v3 = nn.Linear(64, 3 if cfg.wdl else 1)
        if cfg.q_head:
            self.aq = nn.Linear(d, cfg.policy_dim)
            self.ak = nn.Linear(d, cfg.policy_dim)
        if cfg.line_mode == "heads":
            self.line_q = nn.Linear(d, cfg.line_len * cfg.policy_dim)
            self.line_k = nn.Linear(d, cfg.line_len * cfg.policy_dim)
        elif cfg.line_mode == "ar":
            self.mv_from = _embedding(64, d)
            self.mv_to = _embedding(64, d)
            self.mv_step = _embedding(cfg.line_len, d)
            self.line_q = nn.Linear(d, cfg.policy_dim)
            self.line_k = nn.Linear(d, cfg.policy_dim)
            self.line_g = nn.Linear(d, cfg.policy_dim)
            nn.init.zeros_(self.line_g.weight)
            nn.init.ones_(self.line_g.bias)
            self.register_buffer("struct", self.struct_mask(), persistent=False)
        elif cfg.line_mode in ("refine", "diffuse"):
            if cfg.line_mode == "refine":
                assert cfg.core > 0, "line refinement needs a recurrent core (--core)"
            else:
                assert not cfg.core, "diffusion runs on a plain stack (no --core)"
                assert cfg.diff_schedule in ("linear", "cosine"), cfg.diff_schedule
            m = cfg.line_pvs * cfg.line_len
            self.ref_slot = _embedding(m, d)  # which line and which move of it
            self.ref_from = _embedding(64, d)  # predicted moves are fed back as from + to embeddings
            self.ref_to = _embedding(64, d)
            self.ref_norm = nn.RMSNorm(d, eps=1e-5)
            self.ref_q = nn.Linear(d, cfg.policy_dim)
            self.ref_k = nn.Linear(d, cfg.policy_dim)
            self.ref_g = nn.Linear(d, cfg.policy_dim)
            nn.init.zeros_(self.ref_g.weight)
            nn.init.ones_(self.ref_g.bias)
            T = 64 + m + (-(64 + m)) % 8
            allow = torch.zeros(T, T, dtype=torch.bool)
            allow[:, : 64 + m] = True  # squares and line tokens see each other; padding is seen by nobody
            self.register_buffer("struct", torch.zeros(T, T).masked_fill(~allow, float("-inf")), persistent=False)
            if cfg.line_mode == "diffuse":
                self.ref_mask = nn.Parameter(torch.randn(d) * d**-0.5)  # a masked token: slot + mask embedding
        if cfg.world_plies:
            self.wm_norm = nn.RMSNorm(d, eps=1e-5)
            self.wm_head = nn.Linear(d, cfg.world_plies * N_PIECE)

    def world_logits(self, x):
        """(B, world_plies, 64, 13) float32: each square's piece after 1..world_plies main-line moves."""
        B, K = x.shape[0], self.cfg.world_plies
        with torch.autocast(x.device.type, enabled=False):
            y = self.wm_head(self.wm_norm(x[:, :64].float()))
            return y.reshape(B, 64, K, N_PIECE).transpose(1, 2)

    def refine_logits(self, x):
        """(B, m, 4096) move logits of the line tokens from the current state (float32)."""
        c = self.cfg
        m = c.line_pvs * c.line_len
        with torch.autocast(x.device.type, enabled=False):
            y = self.ref_norm(x.float())
            sq, tok = y[:, :64], y[:, 64 : 64 + m]
            lq = self.ref_q(sq)[:, None] * self.ref_g(tok)[:, :, None]  # (B, m, 64, pd)
            lk = self.ref_k(sq)[:, None]
            return (lq @ lk.transpose(-1, -2)).reshape(x.shape[0], m, -1) * c.policy_dim**-0.5

    def refine_feedback(self, lg):
        """Expected from + to embedding of each token's predicted move: (B, m, d)."""
        p = torch.softmax(lg, -1).reshape(lg.shape[0], lg.shape[1], 64, 64)
        return p.sum(-1) @ self.ref_from.weight + p.sum(-2) @ self.ref_to.weight

    def run_blocks(self, x, struct, rel, iters=None, bptt=0, with_world=False):
        """The block stack; with a recurrent core, the core runs `iters` times (default cfg.iters). bptt > 0:
        backprop through only the last bptt repeats (earlier ones run without gradients).
        Returns (x, [line-token logits after each repeat] for line refinement,
        [world-model logits after each repeat] when with_world on a recurrent model)."""
        c = self.cfg
        blk = lambda b, x: b(x, self.templates, struct, rel)
        if not c.core:
            for b in self.blocks:
                x = blk(b, x)
            return x, [], []
        P, C = c.prelude, c.core
        for b in self.blocks[:P]:
            x = blk(b, x)
        e, r = x, iters or c.iters
        m = c.line_pvs * c.line_len if c.line_mode == "refine" else 0
        n_grad = min(bptt, r) if bptt else r
        out, wm = [], []
        for t in range(r):
            # Truncation by detaching, not by turning gradients off: under CUDA autocast a no-grad repeat
            # caches bf16 weight copies without autograd history, the later repeats reuse them, and the
            # core weights then get no gradient at all. (A run-time grad switch also breaks torch.compile.)
            if t and t == r - n_grad:
                x = x.detach()
            if t:
                x = x + self.inject * e
            for b in self.blocks[P : P + C]:
                x = blk(b, x)
            if with_world:
                wm.append(self.world_logits(x))
            if m:
                lg = self.refine_logits(x)
                out.append(lg)
                fb = self.refine_feedback(lg)
                x = torch.cat([x[:, :64], x[:, 64 : 64 + m] + fb.to(x.dtype), x[:, 64 + m :]], 1)
        for b in self.blocks[P + C :]:
            x = blk(b, x)
        return x, out, wm

    def struct_mask(self):
        """(T, T) additive mask for 64 squares + line_pvs * line_len move tokens, padded to a multiple of 8
        so SDPA keeps its fused kernels. Squares see squares only; a move token sees the squares and the
        moves of its own line up to itself; padding tokens see the squares and are seen by nobody."""
        c = self.cfg
        m = c.line_pvs * c.line_len
        T = 64 + m + (-(64 + m)) % 8
        allow = torch.zeros(T, T, dtype=torch.bool)
        allow[:, :64] = True
        for p in range(c.line_pvs):
            for i in range(c.line_len):
                r = 64 + p * c.line_len + i
                allow[r, 64 + p * c.line_len : r + 1] = True
        return torch.zeros(T, T).masked_fill(~allow, float("-inf"))

    def forward(self, boards, aux, with_q: bool = False, lines=None, iters=None, bptt=0, with_wdl: bool = False,
                known=None, steps=None, with_world: bool = False, commit_first: bool = True):
        """boards: (B,64) long, aux: (B,2) long -> policy logits (B,4096) fp32, value logit (B,) fp32
        [, win/draw/loss logits (B,3) fp32 when with_wdl (cfg.wdl models only)]
        [, per-move win-probability logits (B,4096) fp32 when with_q] [, line logits when lines is given]
        [, world-model logits (B, passes, world_plies, 64, 13) when lines is given and with_world].
        iters: core repeats (recurrent models; default cfg.iters). bptt: see run_blocks.
        "diffuse" models: with lines, one pass in which the line tokens with known=True (B, line_pvs*line_len)
        show lines[:, :line_pvs, :line_len] and the rest are masked (known=None: all masked); without lines,
        play: `steps` denoising passes (default cfg.steps, see denoise; commit_first too) and the last pass's outputs."""
        c = self.cfg
        if c.line_mode == "diffuse" and lines is None:
            return self.denoise(boards, aux, steps, with_q=with_q, with_wdl=with_wdl, commit_first=commit_first)["out"]
        x = self.piece(boards) + self.square
        x = x + (self.castle(aux[:, 0]) + self.ep(aux[:, 1]))[:, None]
        c = self.cfg
        struct = None
        rel = None
        if c.rel_graph != "none":
            geom = (self.g_orth, self.g_diag, self.g_knight, self.g_king, self.g_pup, self.g_pdown, self.g_between)
            rel = relations(boards, geom).to(torch.bfloat16 if x.device.type == "cuda" else x.dtype)
        if c.line_mode == "refine":  # line tokens exist at play time too: they start blank
            struct = self.struct
            T, m = struct.shape[0], c.line_pvs * c.line_len
            tok = self.ref_slot.weight[None].expand(x.shape[0], -1, -1)
            x = torch.cat([x, tok, x.new_zeros(x.shape[0], T - 64 - m, x.shape[-1])], 1)
        if c.line_mode == "diffuse":  # lines is given here (play goes through denoise)
            struct = self.struct
            T, m, B = struct.shape[0], c.line_pvs * c.line_len, x.shape[0]
            tok = self.ref_slot.weight[None] + self.ref_mask
            if known is not None:
                mv = lines[:, : c.line_pvs, : c.line_len].reshape(B, m).clamp_min(0)
                shown = self.ref_slot.weight[None] + self.ref_from(mv // 64) + self.ref_to(mv % 64)
                tok = torch.where(known[..., None], shown, tok)
            tok = tok.expand(B, -1, -1)
            x = torch.cat([x, tok, x.new_zeros(B, T - 64 - m, x.shape[-1])], 1)
        if lines is not None and c.line_mode == "ar":
            # lines: (B, P, >=line_len) root-frame from/to indices, -1 = none. Token i of a line embeds move i+1.
            mv = lines[:, : c.line_pvs, : c.line_len].clamp_min(0)
            tok = self.mv_from(mv // 64) + self.mv_to(mv % 64) + self.mv_step.weight[None, None]
            struct = self.struct
            T = struct.shape[0]
            tok = tok.reshape(x.shape[0], -1, x.shape[-1])
            x = torch.cat([x, tok, x.new_zeros(x.shape[0], T - 64 - tok.shape[1], x.shape[-1])], 1)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.device.type == "cuda"):
            x, ref, wm = self.run_blocks(x, struct, rel, iters, bptt, with_world=with_world and c.core > 0)
        if with_world and not c.core:
            wm = [self.world_logits(x)]
        if c.line_mode == "diffuse":
            ref = [self.refine_logits(x)]
        # Policy logits grow past 100, where bfloat16 can't resolve them: heads run in float32.
        with torch.autocast(x.device.type, enabled=False):
            x = self.norm(x.float())
            h = x[:, 64:]
            x = x[:, :64]
            pol = self.pq(x) @ self.pk(x).transpose(1, 2) * self.cfg.policy_dim**-0.5
            B = x.shape[0]
            v = F.gelu(self.v2(F.gelu(self.v1(x)).reshape(B, -1)))
            vo = self.v3(v)
            if c.wdl:  # expected-score logit: log(W + D/2) - log(L + D/2)
                half = vo[:, 1] - math.log(2.0)
                val = torch.logaddexp(vo[:, 0], half) - torch.logaddexp(vo[:, 2], half)
                out = (pol.reshape(B, -1), val) + ((vo,) if with_wdl else ())
            else:
                out = (pol.reshape(B, -1), vo.squeeze(-1))
            if with_q:
                qa = self.aq(x) @ self.ak(x).transpose(1, 2) * self.cfg.policy_dim**-0.5
                out = out + (qa.reshape(B, -1),)
            if lines is not None and c.line_mode != "none":
                pd = c.policy_dim
                if c.line_mode == "refine":  # (B, iters, P, L, 4096): moves 1..L of each PV, after every repeat
                    out = out + (torch.stack(ref, 1).reshape(B, len(ref), c.line_pvs, c.line_len, -1),)
                    return out + ((torch.stack(wm, 1),) if with_world else ())
                if c.line_mode == "diffuse":  # (B, P, L, 4096): moves 1..L of each PV, this pass
                    out = out + (ref[0].reshape(B, c.line_pvs, c.line_len, -1),)
                    return out + ((torch.stack(wm, 1),) if with_world else ())
                if c.line_mode == "heads":  # (B, L, 4096): moves 2..L+1 of the top line
                    lq = self.line_q(x).reshape(B, 64, c.line_len, pd).transpose(1, 2)
                    lk = self.line_k(x).reshape(B, 64, c.line_len, pd).transpose(1, 2)
                    lg = (lq @ lk.transpose(-1, -2)).reshape(B, c.line_len, -1)
                else:  # (B, P, L, 4096): token i of line p predicts that line's move i+2
                    m = c.line_pvs * c.line_len
                    g = self.line_g(h[:, :m])  # (B, m, pd) gates the square bilinear form per token
                    lq = self.line_q(x)[:, None] * g[:, :, None]  # (B, m, 64, pd)
                    lk = self.line_k(x)[:, None]  # (B, 1, 64, pd)
                    lg = (lq @ lk.transpose(-1, -2)).reshape(B, c.line_pvs, c.line_len, -1)
                out = out + (lg * pd**-0.5,)
            if lines is not None and with_world:
                out = out + (torch.stack(wm, 1),)
            return out

    def n_masked(self, s: int, T: int, m: int | None = None) -> int:
        """Line tokens (of m, default all) still masked before denoising pass s (0-based) of T."""
        m = m or self.cfg.line_pvs * self.cfg.line_len
        r = 1 - s / T if self.cfg.diff_schedule == "linear" else math.cos(math.pi * s / (2 * T))
        return min(m, max(0, math.floor(m * r + 0.5)))

    def denoise(self, boards, aux, steps=None, with_q: bool = False, with_wdl: bool = False, with_world: bool = False,
                commit_first: bool = True):
        """Play-time inference of a "diffuse" model: `steps` full passes (default cfg.steps), starting with every
        line token masked. After pass s < T the masked tokens whose predicted move is most confident (top softmax
        probability) are unmasked, n_masked(s) - n_masked(s + 1) of them, and show their argmax move from then on.
        Returns dict: out = forward's outputs of the last pass (policy, value[, wdl][, q]) -> the move played is
        the policy head after the last pass; first_out, first_pass = the first (fully masked) pass's outputs and
        line logits (B, P, L, 4096); line0 = (B, 4096) main line's first-move logits from the pass that unmasked it (else the last);
        moves = (B, P*L) predicted line (committed moves, the rest from the last pass); world = the last pass's
        world-model logits (with_world).
        commit_first=False: the first move of every PV is never unmasked (the schedule runs over the other tokens),
        so the last pass's policy sees imagined replies and continuations but no committed candidate move."""
        c = self.cfg
        T = steps or c.steps
        B, m = boards.shape[0], c.line_pvs * c.line_len
        pred = torch.zeros(B, m, dtype=torch.long, device=boards.device)
        known = torch.zeros(B, m, dtype=torch.bool, device=boards.device)
        # tokens that may be unmasked; the rest stay masked
        open_ = torch.ones(m, dtype=torch.bool, device=boards.device)
        if not commit_first:
            open_[:: c.line_len] = False
        m_open = int(open_.sum())
        res = {}
        line0 = None
        for s in range(T):
            out = self.forward(boards, aux, with_q=with_q, lines=pred.reshape(B, c.line_pvs, c.line_len), with_wdl=with_wdl,
                               known=known, with_world=with_world)
            if with_world:
                res["world"], out = out[-1][:, 0], out[:-1]
            lg = out[-1].reshape(B, m, -1)
            if s == 0:
                res["first_pass"], res["first_out"] = out[-1], out[:-1]
            conf, arg = torch.softmax(lg, -1).max(-1)
            if s == T - 1:
                break
            k = self.n_masked(s, T, m_open) - self.n_masked(s + 1, T, m_open)
            if k <= 0:
                continue
            idx = conf.masked_fill(known | ~open_, -1.0).topk(k, -1).indices
            newly = torch.zeros_like(known).scatter_(1, idx, True)
            pred = torch.where(newly, arg, pred)
            # the main line's first move keeps the logits of the pass that committed it
            line0 = lg[:, 0] if line0 is None else torch.where(newly[:, :1], lg[:, 0], line0)
            known = known | newly
        res["line0"] = lg[:, 0] if line0 is None else torch.where(known[:, :1], line0, lg[:, 0])
        res["moves"] = torch.where(known, pred, arg)
        res["out"] = out[:-1]
        return res


def count_params(m: nn.Module, play_only: bool = False) -> int:
    """play_only: leave out the training-only line-prediction parameters."""
    return sum(p.numel() for n, p in m.named_parameters() if not (play_only and n.startswith(("line_", "mv_", "wm_"))))


def save(m: Pawn, path: str):
    from safetensors.torch import save_file

    save_file({k: v.detach().float().cpu().contiguous() for k, v in m.state_dict().items()}, path + ".safetensors")
    with open(path + ".json", "w") as f:
        json.dump(asdict(m.cfg), f)


def load(path: str, device="cpu") -> Pawn:
    """Loads PyTorch- or MLX-trained weights (same names and shapes)."""
    from safetensors.torch import load_file

    with open(path + ".json") as f:
        m = Pawn(Config(**json.load(f)))
    sd = {k: v.float() for k, v in load_file(path + ".safetensors").items()}
    m.load_state_dict(sd)
    return m.to(device).eval()
