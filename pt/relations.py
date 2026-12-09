"""Exact square-to-square relations from the board, with no parameters (side-to-move frame, a1=0..h8=63).

relations(boards) -> (B, R, 64, 64) bool, query square i (row) to key square j (column):
  0 orth_vis        same rank or file, nothing in between
  1 diag_vis        same diagonal, nothing in between
  2 orth_xray_own   same rank or file, exactly one piece in between, and it is ours (side to move)
  3 orth_xray_opp   ... and it is the opponent's
  4 diag_xray_own   same diagonal, exactly one piece in between, ours
  5 diag_xray_opp   ... the opponent's
  6 knight          a knight's move apart
  7 king            adjacent squares
  8 attacks         the piece on i attacks (or defends) square j
  9 attacked_by     the piece on j attacks (or defends) square i
Rays are piece-agnostic geometry plus occupancy; 8 and 9 also use the piece on the square. An enemy
blocker on a ray is the pin / skewer pattern, our own blocker the discovered-attack pattern.
"""

import torch

NAMES = ("orth_vis", "diag_vis", "orth_xray_own", "orth_xray_opp", "diag_xray_own", "diag_xray_opp",
         "knight", "king", "attacks", "attacked_by")
R = len(NAMES)
GROUPS = {"vis": (0, 1), "xray": (2, 3, 4, 5)}  # for hard masks: a head may attend to the union of a group


def geometry():
    """Constant tables (orth, diag, knight, king, pawn_up, pawn_down, between); a model keeps them as buffers."""
    r, c = torch.arange(64) // 8, torch.arange(64) % 8
    dr, dc = r[None] - r[:, None], c[None] - c[:, None]  # (i, j): offset from i to j
    ne = ~torch.eye(64, dtype=torch.bool)
    orth = ((dr == 0) | (dc == 0)) & ne
    diag = (dr.abs() == dc.abs()) & ne
    knight = ((dr.abs() == 1) & (dc.abs() == 2)) | ((dr.abs() == 2) & (dc.abs() == 1))
    king = (dr.abs() <= 1) & (dc.abs() <= 1) & ne
    pawn_up = (dr == 1) & (dc.abs() == 1)  # own pawns move up the board
    pawn_down = (dr == -1) & (dc.abs() == 1)
    between = torch.zeros(64, 64, 64, dtype=torch.bool)
    for i in range(64):
        for j in range(64):
            if orth[i, j] or diag[i, j]:
                n = max(abs(int(dr[i, j])), abs(int(dc[i, j])))
                sr, sc = int(torch.sign(dr[i, j])), int(torch.sign(dc[i, j]))
                for s in range(1, n):
                    between[i, j, (int(r[i]) + s * sr) * 8 + int(c[i]) + s * sc] = True
    return orth, diag, knight, king, pawn_up, pawn_down, between.reshape(64 * 64, 64).float()


_G = {}


def relations(boards: torch.Tensor, geom=None) -> torch.Tensor:
    """boards: (B, 64) piece ids (0 empty, 1-6 own PNBRQK, 7-12 opponent) -> (B, R, 64, 64) bool.
    geom: geometry() on boards' device (cached here when not given)."""
    if geom is None:
        if boards.device not in _G:
            _G[boards.device] = tuple(t.to(boards.device) for t in geometry())
        geom = _G[boards.device]
    orth, diag, knight, king, pawn_up, pawn_down, between = geom
    p = boards
    own = (p >= 1) & (p <= 6)
    opp = p >= 7
    B = p.shape[0]
    # Pieces strictly between i and j, ours and theirs: one (B,64) x (64,4096) matmul each, exact in fp32.
    n_own = (own.float() @ between.T).reshape(B, 64, 64)
    n_opp = (opp.float() @ between.T).reshape(B, 64, 64)
    cnt = n_own + n_opp
    vis = cnt == 0
    x_own, x_opp = (cnt == 1) & (n_own == 1), (cnt == 1) & (n_opp == 1)
    ov, dv = orth & vis, diag & vis
    t = torch.where(p > 0, (p - 1) % 6, torch.full_like(p, -1))  # 0 P 1 N 2 B 3 R 4 Q 5 K
    T = lambda k: (t == k)[:, :, None]
    att = (T(1) & knight) | (T(5) & king) | (T(2) & dv) | (T(3) & ov) | (T(4) & (ov | dv)) | (
        T(0) & torch.where(own[:, :, None], pawn_up, pawn_down))
    e = lambda m: m.expand(B, 64, 64)
    return torch.stack([ov, dv, orth & x_own, orth & x_opp, diag & x_own, diag & x_opp,
                        e(knight), e(king), att, att.transpose(1, 2)], 1)
