"""Which move concepts does the 9M mis-weigh? An upper bound for every hand-written logit circuit.

    PYTHONPATH=. python tools/ws_bias.py collect START END out.pt     (rows of data/ws/fit.npz)
    PYTHONPATH=. python tools/ws_bias.py report out_*.pt

For a concept phi(position, move), adding w * phi to the logits changes cross-entropy by -g w + h w^2 / 2 to second order, with
g = E sum_m (p_SF - p_net) phi and h = E Var_net(phi). So w* = g / h and the most it can win is g^2 / 2h nats. The report
computes w* on one half of the rows and the realised gain (exact) on the other half.
"""
import sys

import chess
import numpy as np
import torch

from tools.hooked import Hooked, board_of
from tools.ws_classify import V, see_sq

NAMES = ["SEE lost on to-square", "material taken", "static win of the capture", "other own piece left hanging (value)", "gives check", "is mate",
         "allows mate in 1", "allows a check", "saves an attacked piece", "threat made (static win next)", "pawn move", "knight move", "bishop move",
         "rook move", "queen move", "king move", "castling", "promotion", "goes forward", "sound sacrifice shape (SEE<0, check)", "to-square attacked by pawn",
         "opponent replies available", "recapture shape (takes a defended piece)"]


def feats(b, m):
    pt, us = b.piece_type_at(m.from_square), b.turn
    cap = 1 if b.is_en_passant(m) else (V[b.piece_type_at(m.to_square)] if b.piece_at(m.to_square) else 0)
    chk = b.gives_check(m)
    attacked = b.is_attacked_by(not us, m.from_square)
    cast = b.is_castling(m)
    b.push(m)
    lost = min(see_sq(b, m.to_square), 9)
    hang = min(max([see_sq(b, s) for s in chess.SquareSet(b.occupied_co[us]) if s != m.to_square and b.is_attacked_by(not us, s)] or [0]), 9)
    pawnatt = bool(b.attackers(not us, m.to_square) & b.pieces(1, not us))
    dfd = b.is_attacked_by(not us, m.to_square)
    n, am1, ac = 0, False, False
    for r in b.legal_moves:
        n += 1
        if b.gives_check(r):
            ac = True
            b.push(r)
            am1 = am1 or b.is_checkmate()
            b.pop()
    mate = chk and n == 0
    thr = 0
    if not chk:
        b.push(chess.Move.null())
        thr = min(max([see_sq(b, s) for s in chess.SquareSet(b.occupied_co[not us] & ~b.kings) if b.is_attacked_by(us, s)] or [0]), 9)
        b.pop()
    b.pop()
    dr = (chess.square_rank(m.to_square) - chess.square_rank(m.from_square)) * (1 if us else -1)
    return [lost / 3, cap / 3, (cap - lost) / 3 if cap else 0, hang / 3, chk, mate, am1, ac, attacked and not lost, thr / 3] + [pt == k for k in range(1, 7)] + \
        [cast, bool(m.promotion), dr / 3, lost > cap and chk, pawnatt, n / 30, bool(cap) and dfd]


if __name__ != "__main__":
    pass
elif sys.argv[1] == "collect":
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    a, z = int(sys.argv[2]), int(sys.argv[3])
    d = np.load("data/ws/fit.npz")
    B, A, M, P = (d[k][a:z] for k in ("boards", "aux", "moves", "probs"))
    pol = Hooked("weights/n9_full_ema").batched(torch.tensor(B.astype(np.int64)), torch.tensor(A.astype(np.int64)), bs=128)[0]
    F, G, T, R = [], [], [], []
    for r in range(z - a):
        bd = board_of(B[r], A[r])
        for i, p in zip(M[r], P[r]):
            if i >= 4096:
                break
            m = chess.Move(int(i) // 64, int(i) % 64)
            if m not in bd.legal_moves:
                m.promotion = 5
            F.append(feats(bd, m)), G.append(float(pol[r, int(i)])), T.append(float(p)), R.append(r)
    torch.save({"F": torch.tensor(np.array(F, dtype=np.float32)), "g": torch.tensor(G), "p": torch.tensor(T), "r": torch.tensor(R), "n": z - a}, sys.argv[4])
else:
    ds = [torch.load(f) for f in sys.argv[2:]]
    off = np.cumsum([0] + [d["n"] for d in ds])
    F, g, p = (torch.cat([d[k] for d in ds]).double() for k in ("F", "g", "p"))
    r = torch.cat([d["r"] + int(o) for d, o in zip(ds, off)])
    N = int(off[-1])
    p = p / torch.zeros(N).double().index_add_(0, r, p)[r]

    def lsm(x):
        mx = torch.full((N,), -1e30).double().scatter_reduce_(0, r, x, "amax")
        return x - mx[r] - torch.zeros(N).double().index_add_(0, r, (x - mx[r]).exp()).log()[r]

    def ce(x):
        return torch.zeros(N).double().index_add_(0, r, -p * lsm(x))

    q, base = lsm(g).exp(), ce(g)
    half = torch.arange(N) % 2 == 0
    print(N, "positions, cross-entropy", round(float(base.mean()), 4))

    def solve(X):
        """Newton weights from the even rows, realised gain on the odd rows (mean, s.e.)."""
        mu = torch.zeros(N, X.shape[1]).double().index_add_(0, r, q[:, None] * X)
        C, w = X - mu[r], half[r].double()
        gr = ((w * (p - q))[:, None] * C).sum(0)
        H = (C * (w * q)[:, None]).T @ C
        W = torch.linalg.solve(H + 1e-6 * H.trace() / len(H) * torch.eye(len(H)).double(), gr)
        dlt = (base - ce(g + X @ W))[~half]
        return W, float(dlt.mean()), float(dlt.std() / len(dlt) ** 0.5)

    for j in range(F.shape[1]):
        W, m, s = solve(F[:, [j]])
        print(f"{NAMES[j]:42s} weight {float(W[0]):+.3f}  held-out gain {m * 1e3:+.3f} +/- {s * 1e3:.3f} millinats")
    W, m, s = solve(F)
    print(f"all {F.shape[1]} together: held-out gain {m * 1e3:+.3f} +/- {s * 1e3:.3f} millinats")
    W, m, s = solve(g[:, None])
    print(f"(reference) global sharpness: weight {float(W[0]):+.3f}, {m * 1e3:+.3f} +/- {s * 1e3:.3f}")
