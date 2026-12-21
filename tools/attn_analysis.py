"""Interpretability statistics for a checkpoint over many positions (CPU, a few minutes).

    PYTHONPATH=. python tools/attn_analysis.py weights/n9_full_ema data/lichess/val.npz 1000

Attention logits in each layer are a sum of three parts (pt/model.py, Block.forward):
  content   q . k / sqrt(d_head)              learned from the position
  position  a learned weight per board offset (15 x 15 per head): the same for any piece or position
  relation  q . r_k for each relation that holds between two squares (pt/relations.py): what the model
            is told about the board, weighted by what the query asks for
For each head this reports where its attention goes (knight offsets, own file behind, diagonal
neighbours, own square) against chance, and how much of the pattern the two bias terms produce on their
own. It also runs the logit lens (final norm + policy head after every layer) against Stockfish's best
move, and how often each layer's top move is a capture.
"""

import sys

import numpy as np
import torch

from pt.model import REL_IDX, load
from pt.relations import relations

src, data, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = load(src).eval()
c = m.cfg
d = np.load(data)
B = torch.tensor(d["boards"][:n].astype(np.int64))
A = torch.tensor(d["aux"][:n].astype(np.int64))
MV, PR = d["moves"][:n].astype(np.int64), d["probs"][:n]

r, f = np.arange(64) // 8, np.arange(64) % 8
dr, df = r[None] - r[:, None], f[None] - f[:, None]  # offset from query i to key j
CATS = {
    "knight offset": (np.abs(dr) * np.abs(df) == 2),
    "own file, behind": (df == 0) & (dr < 0),
    "diagonal neighbour": (np.abs(dr) == 1) & (np.abs(df) == 1),
    "own square": (dr == 0) & (df == 0),
}


def soft(x):
    return torch.softmax(x, -1)


stats = []  # per layer, per head
lens_top = []
with torch.no_grad():
    x = m.piece(B) + m.square
    x = x + (m.castle(A[:, 0]) + m.ep(A[:, 1]))[:, None]
    geom = (m.g_orth, m.g_diag, m.g_knight, m.g_king, m.g_pup, m.g_pdown, m.g_between)
    rel = relations(B, geom).float()
    own = ((B >= 1) & (B <= 6)).numpy()  # queries: the side to move's pieces
    for li, b in enumerate(m.blocks):
        D = x.shape[-1]
        hd = D // b.h
        y = b.n1(x)
        q, k, v = b.qkv(y).reshape(n, 64, 3, b.h, hd).permute(2, 0, 3, 1, 4)
        q, k = b.qn(q), b.kn(k)
        content = q @ k.transpose(-1, -2) * hd**-0.5
        pos = b.rel.reshape(b.h, 225)[:, REL_IDX].reshape(1, b.h, 64, 64).expand(n, -1, -1, -1) if b.rel is not None else torch.zeros_like(content)
        graph = b.rel_graph_bias(q, rel) if b.rk is not None or b.rg is not None else torch.zeros_like(content)
        full = soft(content + pos + graph)
        parts = {"full": full, "position only": soft(pos), "relation only": soft(graph), "both biases": soft(pos + graph), "content only": soft(content)}
        row = []
        for h in range(b.h):
            e = {}
            for name, att in parts.items():
                a = att[:, h].numpy()  # (n, 64, 64)
                e[name] = {cat: float((a * msk[None]).sum(-1)[own].mean()) for cat, msk in CATS.items()}
            # how close the bias-only pattern is to the real one: mean total-variation distance, own-piece queries
            tv = lambda p: float((0.5 * np.abs(full[:, h].numpy() - p[:, h].numpy()).sum(-1))[own].mean())
            e["tv"] = {k_: tv(parts[k_]) for k_ in ["both biases", "content only"]}
            e["entropy"] = float((-(full[:, h] * torch.log(full[:, h] + 1e-12)).sum(-1)).numpy()[own].mean())
            row.append(e)
        stats.append(row)
        x = x + b.proj((full @ v).transpose(1, 2).reshape(n, 64, D))
        g, u = b.up(b.n2(x)).chunk(2, dim=-1)
        x = x + b.down(torch.nn.functional.silu(g) * u)
        xn = m.norm(x)
        pol = (m.pq(xn) @ m.pk(xn).transpose(1, 2) * c.policy_dim**-0.5).reshape(n, -1).numpy()
        tops = []
        for i in range(n):
            legal = MV[i][MV[i] < 4096].astype(np.int64)
            tops.append(int(legal[np.argmax(pol[i][legal])]))
        lens_top.append(tops)

chance = {cat: float((msk.sum(-1) / 64)[None].repeat(n, 0)[own].mean()) for cat, msk in CATS.items()}
L = len(stats)
print(f"{src}: {n} positions, queries = the side to move's pieces\n")
print("chance (uniform attention):", ", ".join(f"{k} {v:.1%}" for k, v in chance.items()))
for li in [0, L // 2, L - 1]:
    print(f"\nlayer {li + 1}")
    for h, e in enumerate(stats[li]):
        f_, b_ = e["full"], e["both biases"]
        print(f"  head {h + 1}: entropy {e['entropy']:.2f} | " + " | ".join(f"{cat} {f_[cat]:.0%} (biases alone {b_[cat]:.0%})" for cat in CATS)
              + f" | distance to biases-only {e['tv']['both biases']:.2f}, to content-only {e['tv']['content only']:.2f}")
        top = max(CATS, key=lambda cat: f_[cat] / chance[cat])  # the head's most over-represented pattern
        print(f"          strongest pattern: {top} {f_[top]:.0%} vs chance {chance[top]:.1%}; "
              f"position table alone {e['position only'][top]:.0%}, relation input alone {e['relation only'][top]:.0%}, "
              f"content alone {e['content only'][top]:.0%}")

best = np.array([MV[i][np.argmax(PR[i])] for i in range(n)])
cap = lambda mv: np.array([B[i, t % 64].item() >= 7 for i, t in enumerate(mv)])
print("\nlogit lens vs Stockfish's best move")
print(f"  Stockfish's best move is a capture in {cap(best).mean():.0%} of positions")
final = np.array(lens_top[-1])
for li, tops in enumerate(lens_top):
    tops = np.array(tops)
    print(f"  layer {li + 1:2d}: top-1 = Stockfish {np.mean(tops == best):.0%} | = final layer {np.mean(tops == final):.0%} | top move is a capture {cap(tops).mean():.0%}")
