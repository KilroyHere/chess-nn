"""Follow-up to ws_bias.py: a two-ply concept (a safe quiet reply that forks) and a positive control (one-ply value lookahead).

    PYTHONPATH=. python tools/ws_bias2.py collect START END out.pt ;  python tools/ws_bias2.py report out_*.pt
Only moves with p_net or p_SF above 0.5% are kept and both distributions renormalised over them.
"""
import sys

import chess
import numpy as np
import torch

from pawn.board import encode_fen
from tools.hooked import Hooked, board_of
from tools.ws_classify import see_sq


def fork(b, m):
    """After m: the most the opponent wins with a safe quiet reply that makes two threats (a check counts as one)."""
    b.push(m)
    us, best = not b.turn, 0  # `us` made m; b.turn is the opponent
    for r in list(b.legal_moves):
        if b.is_capture(r) or r.promotion:
            continue
        chk = b.gives_check(r)
        b.push(r)
        if see_sq(b, r.to_square) == 0:
            t = b.copy(stack=False)
            t.turn, t.ep_square = not us, None
            wins = sorted((see_sq(t, s) for s in chess.SquareSet(t.occupied_co[us] & ~t.kings) if t.is_attacked_by(not us, s)), reverse=True)
            v = (wins[0] if wins else 0) if chk else (wins[1] if len(wins) > 1 else 0)
            best = max(best, min(v, 9))
        b.pop()
    b.pop()
    return best / 3


if sys.argv[1] == "collect":
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    a, z = int(sys.argv[2]), int(sys.argv[3])
    d = np.load("data/ws/fit.npz")
    B, A, M, P = (d[k][a:z] for k in ("boards", "aux", "moves", "probs"))
    hk = Hooked("weights/n9_full_ema")
    pol = hk.batched(torch.tensor(B.astype(np.int64)), torch.tensor(A.astype(np.int64)), bs=128)[0]
    F, G, T, R, kids = [], [], [], [], []
    for r in range(z - a):
        bd = board_of(B[r], A[r])
        ok = M[r] < 4096
        idx, p = M[r][ok].astype(int), P[r][ok].astype(float)
        q = torch.softmax(pol[r][idx], 0).numpy()
        for i, pp, qq in zip(idx, p, q):
            if pp < 0.005 and qq < 0.005:
                continue
            m = chess.Move(int(i) // 64, int(i) % 64)
            if m not in bd.legal_moves:
                m.promotion = 5
            F.append(fork(bd, m)), G.append(float(pol[r, i])), T.append(pp), R.append(r)
            bd.push(m)
            kids.append(encode_fen(bd.fen()))
            term = bd.is_checkmate()
            bd.pop()
            kids[-1] = (kids[-1][0], (kids[-1][1], kids[-1][2]), term)
    v = hk.batched(torch.tensor(np.stack([k[0] for k in kids]).astype(np.int64)), torch.tensor(np.array([k[1] for k in kids], dtype=np.int64)), bs=128)[1]
    v = torch.where(torch.tensor([k[2] for k in kids]), torch.tensor(-9.0), v).clamp(-9, 9)
    torch.save({"F": torch.stack([torch.tensor(F), -v], 1), "g": torch.tensor(G), "p": torch.tensor(T), "r": torch.tensor(R), "n": z - a}, sys.argv[4])
else:
    import tools.ws_bias as W

    W.NAMES[:2] = ["opponent has a safe quiet fork (value)", "POSITIVE CONTROL: value after the move"]
    src = open(W.__file__).read()
    exec(src[src.index("    ds = [torch.load"):].replace("\n    ", "\n").lstrip(), {**vars(W), "sys": sys})
