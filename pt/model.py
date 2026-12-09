"""Pawn in PyTorch: the same architecture as pawn/model.py (MLX), plus experiment options.

Parameter names match the MLX model, so weights convert both ways through safetensors.
"""

import json
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from pawn.board import N_CASTLE, N_EP, N_PIECE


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
    line_mode: str = "none"
    line_len: int = 0
    line_pvs: int = 1  # "ar": how many multi-PV lines per position become move tokens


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
    def __init__(self, cfg: Config):
        super().__init__()
        d, h = cfg.dim, cfg.heads
        self.h = h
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

    def forward(self, x, templates, struct=None):
        """struct: (T, T) additive mask (0 / -inf) when x carries move tokens after the 64 squares."""
        B, T, D = x.shape
        y = self.n1(x)
        q, k, v = self.qkv(y).reshape(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = self.qn(q), self.kn(k)
        bias = self.gab(y[:, :64], templates) if self.gab is not None else None
        if self.rel is not None:
            rel = self.rel.reshape(self.h, 225)[:, REL_IDX.to(x.device)].reshape(1, self.h, 64, 64)
            bias = rel if bias is None else bias + rel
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
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.RMSNorm(d, eps=1e-5)
        self.pq = nn.Linear(d, cfg.policy_dim)
        self.pk = nn.Linear(d, cfg.policy_dim)
        self.v1 = nn.Linear(d, cfg.value_dim)
        self.v2 = nn.Linear(64 * cfg.value_dim, 64)
        self.v3 = nn.Linear(64, 1)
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

    def forward(self, boards, aux, with_q: bool = False, lines=None):
        """boards: (B,64) long, aux: (B,2) long -> policy logits (B,4096) fp32, value logit (B,) fp32
        [, per-move win-probability logits (B,4096) fp32 when with_q]"""
        x = self.piece(boards) + self.square
        x = x + (self.castle(aux[:, 0]) + self.ep(aux[:, 1]))[:, None]
        c = self.cfg
        struct = None
        if lines is not None and c.line_mode == "ar":
            # lines: (B, P, >=line_len) root-frame from/to indices, -1 = none. Token i of a line embeds move i+1.
            mv = lines[:, : c.line_pvs, : c.line_len].clamp_min(0)
            tok = self.mv_from(mv // 64) + self.mv_to(mv % 64) + self.mv_step.weight[None, None]
            struct = self.struct
            T = struct.shape[0]
            tok = tok.reshape(x.shape[0], -1, x.shape[-1])
            x = torch.cat([x, tok, x.new_zeros(x.shape[0], T - 64 - tok.shape[1], x.shape[-1])], 1)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.device.type == "cuda"):
            for b in self.blocks:
                x = b(x, self.templates, struct)
        # Policy logits grow past 100, where bfloat16 can't resolve them: heads run in float32.
        with torch.autocast(x.device.type, enabled=False):
            x = self.norm(x.float())
            h = x[:, 64:]
            x = x[:, :64]
            pol = self.pq(x) @ self.pk(x).transpose(1, 2) * self.cfg.policy_dim**-0.5
            B = x.shape[0]
            v = F.gelu(self.v2(F.gelu(self.v1(x)).reshape(B, -1)))
            out = (pol.reshape(B, -1), self.v3(v).squeeze(-1))
            if with_q:
                qa = self.aq(x) @ self.ak(x).transpose(1, 2) * self.cfg.policy_dim**-0.5
                out = out + (qa.reshape(B, -1),)
            if lines is not None and c.line_mode != "none":
                pd = c.policy_dim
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
            return out


def count_params(m: nn.Module, play_only: bool = False) -> int:
    """play_only: leave out the training-only line-prediction parameters."""
    return sum(p.numel() for n, p in m.named_parameters() if not (play_only and n.startswith(("line_", "mv_"))))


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
