"""Compare MLX and PyTorch Pawn outputs on the same positions.

Stage 1 (torch venv):  python tools/parity.py torch <weights> <out.npz>
Stage 2 (mlx venv):    python tools/parity.py mlx <weights> <out.npz>
"""

import sys

import chess
import numpy as np

sys.path.insert(0, "work/pawn")
from pawn.board import encode_fen  # noqa: E402


def positions(n=256, seed=0):
    rng = np.random.default_rng(seed)
    fens = []
    while len(fens) < n:
        b = chess.Board()
        for _ in range(int(rng.integers(0, 80))):
            ms = list(b.legal_moves)
            if not ms:
                break
            b.push(ms[int(rng.integers(len(ms)))])
        if not b.is_game_over():
            fens.append(b.fen())
    enc = [encode_fen(f) for f in fens]
    return np.array([e[0] for e in enc]).astype(np.int32), np.array([[e[1], e[2]] for e in enc]).astype(np.int32)


mode, path, out = sys.argv[1:4]
boards, aux = positions()
if mode == "torch":
    import torch

    from pt.model import load

    m = load(path)
    with torch.no_grad():
        p, v = m(torch.tensor(boards).long(), torch.tensor(aux).long())
    np.savez(out, pol=p.numpy(), val=v.numpy())
else:
    import mlx.core as mx

    from pawn.model import load

    m = load(path)
    p, v = m(mx.array(boards), mx.array(aux))
    ref = np.load(out)
    p, v = np.array(p), np.array(v)
    print(f"max |policy diff| {np.abs(p - ref['pol']).max():.2e}  max |value diff| {np.abs(v - ref['val']).max():.2e}  "
          f"argmax agreement {(p.argmax(-1) == ref['pol'].argmax(-1)).mean():.4f}")
