"""Export a checkpoint to ONNX for the browser (ONNX Runtime Web), with float16 weights.

    PYTHONPATH=. python tools/export_onnx.py weights/n9_full_ema site/models/n9.onnx

Inputs:  boards (B, 64) int64 piece ids, side-to-move frame; aux (B, 2) int64 castling and en-passant ids
         (pawn/board.py encode_fen).
Outputs: policy (B, 4096) float32 from*64+to logits; win (B,) expected score for the side to move;
         wdl (B, 3) win/draw/loss probabilities (models without a WDL head output [win, 0, 1-win]);
         and, for the page's "how it works" views (fetch them only when needed; play asks for the first three):
         layer_policy (B, L, 4096) the policy head applied after every layer (a "logit lens"),
         attn (B, L, H, 64, 64) attention probabilities, query square to key square,
         rel (B, 10, 64, 64) uint8 the exact piece relations behind the relation bias (pt/relations.py).
Plain models only (no recurrent core, line tokens or q head).
Weights are stored as float16 and cast to float32 inside the graph, so the download halves and the
arithmetic stays float32. Checks the result against PyTorch on random positions from games.
"""

import sys

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper

import torch.nn.functional as F

from pt.model import REL_IDX, load


class RMSNorm(torch.nn.Module):
    """nn.RMSNorm in basic ops (older ONNX opsets have no RMSNorm)."""

    def __init__(self, n: torch.nn.RMSNorm):
        super().__init__()
        self.weight, self.eps = n.weight, n.eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def swap_rmsnorm(mod: torch.nn.Module):
    for name, ch in mod.named_children():
        if isinstance(ch, torch.nn.RMSNorm):
            setattr(mod, name, RMSNorm(ch))
        else:
            swap_rmsnorm(ch)


def relations_onnx(boards, geom):
    """pt.relations.relations with its one boolean torch.where written as and/or (ONNX Runtime has no bool Where)."""
    orth, diag, knight, king, pawn_up, pawn_down, between = geom
    p = boards
    own = (p >= 1) & (p <= 6)
    opp = p >= 7
    B = p.shape[0]
    n_own = (own.float() @ between.T).reshape(B, 64, 64)
    n_opp = (opp.float() @ between.T).reshape(B, 64, 64)
    cnt = n_own + n_opp
    vis = cnt == 0
    x_own, x_opp = (cnt == 1) & (n_own == 1), (cnt == 1) & (n_opp == 1)
    ov, dv = orth & vis, diag & vis
    t = torch.where(p > 0, (p - 1) % 6, torch.full_like(p, -1))
    T = lambda k: (t == k)[:, :, None]
    o = own[:, :, None]
    pawn = (o & pawn_up) | (~o & pawn_down)
    att = (T(1) & knight) | (T(5) & king) | (T(2) & dv) | (T(3) & ov) | (T(4) & (ov | dv)) | (T(0) & pawn)
    e = lambda m: m.expand(B, 64, 64)
    return stack([ov, dv, orth & x_own, orth & x_opp, diag & x_own, diag & x_opp,
                  e(knight), e(king), att, att.transpose(1, 2)], 1)


def stack(ts, dim):
    """torch.stack as a tree of small concatenations: WebGPU kernels take at most 8 storage buffers, so an
    ONNX Concat of 10+ inputs fails there."""
    ts = [t.unsqueeze(dim) for t in ts]
    while len(ts) > 1:
        ts = [torch.cat(ts[i:i + 4], dim) if len(ts[i:i + 4]) > 1 else ts[i] for i in range(0, len(ts), 4)]
    return ts[0]


def logaddexp(a, b):
    m = torch.maximum(a, b)
    return m + torch.log1p(torch.exp(-(a - b).abs()))


class Wrap(torch.nn.Module):
    """The model's forward pass written out block by block, so attention probabilities and every layer's
    policy can be outputs. Same arithmetic as pt/model.py (checked against it in main)."""

    def __init__(self, m):
        super().__init__()
        c = m.cfg
        assert not c.core and c.line_mode == "none" and not c.q_head, "plain models only"
        self.m = m

    def forward(self, boards, aux):
        m, c = self.m, self.m.cfg
        B = boards.shape[0]
        x = m.piece(boards) + m.square
        x = x + (m.castle(aux[:, 0]) + m.ep(aux[:, 1]))[:, None]
        rel = None
        if c.rel_graph != "none":
            geom = (m.g_orth, m.g_diag, m.g_knight, m.g_king, m.g_pup, m.g_pdown, m.g_between)
            rel = relations_onnx(boards, geom)
        relf = rel.float() if rel is not None else None
        attns, lpols = [], []
        head = lambda h: (m.pq(h) @ m.pk(h).transpose(1, 2) * c.policy_dim**-0.5).reshape(B, -1)
        for b in m.blocks:
            D = x.shape[-1]
            hd = D // b.h
            y = b.n1(x)
            q, k, v = b.qkv(y).reshape(B, 64, 3, b.h, hd).permute(2, 0, 3, 1, 4)
            q, k = b.qn(q), b.kn(k)
            s = q @ k.transpose(-1, -2) * hd**-0.5
            if b.gab is not None:
                s = s + b.gab(y, m.templates)
            if b.rel is not None:
                s = s + b.rel.reshape(b.h, 225)[:, REL_IDX].reshape(1, b.h, 64, 64)
            if relf is not None and (b.rg is not None or b.rk is not None):
                s = s + b.rel_graph_bias(q, relf)
            p = torch.softmax(s, -1)
            attns.append(p)
            x = x + b.proj((p @ v).transpose(1, 2).reshape(B, 64, D))
            g, u = b.up(b.n2(x)).chunk(2, dim=-1)
            x = x + b.down(F.silu(g) * u)
            lpols.append(head(m.norm(x)))
        xn = m.norm(x)
        pol = lpols[-1]
        vo = m.v3(F.gelu(m.v2(F.gelu(m.v1(xn)).reshape(B, -1))))
        if c.wdl:
            wdl = torch.softmax(vo, -1)
            win = wdl[:, 0] + 0.5 * wdl[:, 1]  # = sigmoid of the model's expected-score logit
        else:
            win = torch.sigmoid(vo.squeeze(-1))
            wdl = torch.stack([win, torch.zeros_like(win), 1 - win], -1)
        out = (pol, win, wdl, stack(lpols, 1), stack(attns, 1))
        rel_u8 = rel.to(torch.uint8) if rel is not None else torch.zeros(B, 10, 64, 64, dtype=torch.uint8)
        return out + (rel_u8,)


class Ref(torch.nn.Module):
    """pt/model.py as is: what the export must match."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, boards, aux):
        out = self.m(boards, aux, with_wdl=self.m.cfg.wdl)
        win = torch.sigmoid(out[1])
        wdl = torch.softmax(out[2], -1) if self.m.cfg.wdl else torch.stack([win, torch.zeros_like(win), 1 - win], -1)
        return out[0], win, wdl


def split_concats(model: onnx.ModelProto, k: int = 4) -> onnx.ModelProto:
    """Rewrite every Concat of more than k inputs as a tree of Concats of at most k. WebGPU kernels take at
    most 8 storage buffers, and the exporter merges nested concatenations back into one node."""
    g = model.graph
    nodes, n_new = [], 0
    for n in g.node:
        if n.op_type != "Concat" or len(n.input) <= k:
            nodes.append(n)
            continue
        axis = next(a.i for a in n.attribute if a.name == "axis")
        ins = list(n.input)
        while len(ins) > k:
            nxt = []
            for i in range(0, len(ins), k):
                part = ins[i:i + k]
                if len(part) == 1:
                    nxt.append(part[0])
                    continue
                out = f"{n.name}_part{n_new}"
                n_new += 1
                nodes.append(helper.make_node("Concat", part, [out], axis=axis, name=out))
                nxt.append(out)
            ins = nxt
        nodes.append(helper.make_node("Concat", ins, list(n.output), axis=axis, name=n.name))
    del g.node[:]
    g.node.extend(nodes)
    return model


def to_fp16_weights(model: onnx.ModelProto) -> onnx.ModelProto:
    """Store float32 initializers as float16 and insert a Cast back to float32 in front of their users."""
    g = model.graph
    keep, casts = [], []
    for init in g.initializer:
        if init.data_type == onnx.TensorProto.FLOAT and np.prod(init.dims) >= 16:
            a = numpy_helper.to_array(init).astype(np.float16)
            h = numpy_helper.from_array(a, init.name + "_f16")
            keep.append(h)
            casts.append(helper.make_node("Cast", [h.name], [init.name], to=onnx.TensorProto.FLOAT))
        else:
            keep.append(init)
    del g.initializer[:]
    g.initializer.extend(keep)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    return model


def main():
    src, dst = sys.argv[1:3]
    m = load(src).eval()
    ref = Ref(load(src).eval()).eval()  # untouched PyTorch model for the parity check
    swap_rmsnorm(m)
    w = Wrap(m).eval()
    from pawn.board import encode_fen
    import chess
    rng = np.random.default_rng(0)
    fens = []
    for _ in range(64):
        b = chess.Board()
        for _ in range(int(rng.integers(0, 60))):
            ms = list(b.legal_moves)
            if not ms or b.is_game_over():
                break
            b.push(ms[int(rng.integers(len(ms)))])
        if not b.is_game_over():
            fens.append(b.fen())
    enc = [encode_fen(f) for f in fens]
    boards = torch.tensor(np.stack([e[0] for e in enc]).astype(np.int64))
    aux = torch.tensor(np.array([(e[1], e[2]) for e in enc], dtype=np.int64))
    import pt.model
    rel0, lae0 = pt.model.relations, torch.logaddexp
    pt.model.relations, torch.logaddexp = relations_onnx, logaddexp  # export-only, exact rewrites
    torch.onnx.export(w, (boards[:2], aux[:2]), dst, input_names=["boards", "aux"], output_names=["policy", "win", "wdl", "layer_policy", "attn", "rel"],
                      dynamic_axes={k: {0: "B"} for k in ["boards", "aux", "policy", "win", "wdl", "layer_policy", "attn", "rel"]},
                      opset_version=18, dynamo=False)
    pt.model.relations, torch.logaddexp = rel0, lae0
    model = split_concats(to_fp16_weights(onnx.load(dst)))
    onnx.checker.check_model(model)
    wide = [n.name for n in model.graph.node if n.op_type == "Concat" and len(n.input) > 7]
    assert not wide, f"Concat nodes too wide for WebGPU: {wide}"
    onnx.save(model, dst)

    import onnxruntime as ort
    s = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
    p, v, d, lp, at, rl = s.run(None, {"boards": boards.numpy(), "aux": aux.numpy()})
    from pt.relations import relations
    assert (rl == relations(boards).numpy()).all(), "relations differ"
    assert np.allclose(at.sum(-1), 1, atol=1e-3) and np.abs(lp[:, -1] - p).max() == 0
    with torch.no_grad():
        tp, tv, td = (t.numpy() for t in ref(boards, aux))
    from pt.engine import legal_moves
    same = 0
    for k, f in enumerate(fens):
        idx = [i for i, _ in legal_moves(chess.Board(f), f.split()[1] == "b")]
        same += int(np.argmax(p[k][idx]) == np.argmax(tp[k][idx]))
    print(f"{dst}: {len(fens)} positions, best move agrees on {same}; max |policy diff| "
          f"{np.abs(p - tp).max():.3g}, |win diff| {np.abs(v - tv).max():.3g}, |wdl diff| {np.abs(d - td).max():.3g}")


if __name__ == "__main__":
    main()
