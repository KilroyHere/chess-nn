"""Future boards along a line, vectorised in torch (the world-model targets of the DIFF20 pilot).

Everything stays in the root frame of pawn/board.py: square indices as the model sees them (mirrored with
sq ^ 56 when black is to move at the root), piece ids 1-6 for the root side to move ("own") and 7-12 for
the opponent, whoever is to move after some plies. The line's moves are root-frame from*64+to indices
(prep.py), so a move of either side applies to the root-frame board directly.
"""

import torch

OWN_PAWN, OWN_QUEEN, OWN_KING = 1, 5, 6
OPP_PAWN, OPP_QUEEN, OPP_KING = 7, 11, 12


def apply_moves(boards, line, plies: int):
    """boards: (B, 64) long root-frame piece ids; line: (B, >= plies) long root-frame from*64+to, -1 = none.
    Ply k (0-based) is a move of the root side when k is even, of the opponent when k is odd.

    Returns (future (B, plies, 64) long: the board after 1..plies moves, ok (B, plies) bool). ok is False
    from the first ply whose move is missing (-1) or does not look legal: no piece of the side to move on
    the from-square, or a piece of that side on the to-square. Rows that are not ok keep the last good
    board (their targets are masked by the caller).

    Captures replace the piece on the to-square; castling (the king moves two files) also moves the rook
    (h-file rook to the f-file, a-file rook to the d-file, same rank); a pawn moving diagonally to an empty
    square captures en passant (the pawn beside it, on the from-rank, is removed); a pawn reaching the last
    rank (rank 8 for the root side, rank 1 for the opponent in the root frame) becomes a queen: from/to
    indices cannot express under-promotions, so they are counted as queen promotions."""
    B = boards.shape[0]
    ar = torch.arange(B, device=boards.device)
    cur = boards.long()
    ok = torch.ones(B, dtype=torch.bool, device=boards.device)
    outs, oks = [], []
    for k in range(plies):
        mv = line[:, k].long()
        ok = ok & (mv >= 0)
        mvc = mv.clamp_min(0)
        f, t = mvc // 64, mvc % 64
        pc, cap = cur[ar, f], cur[ar, t]
        if k % 2 == 0:  # the root side moves
            mover, other = (pc >= 1) & (pc <= 6), (cap >= 1) & (cap <= 6)
        else:
            mover, other = pc >= 7, cap >= 7
        ok = ok & mover & ~other
        fr, ff, tr, tf = f // 8, f % 8, t // 8, t % 8
        pawn = (pc == OWN_PAWN) | (pc == OPP_PAWN)
        promo = ((pc == OWN_PAWN) & (tr == 7)) | ((pc == OPP_PAWN) & (tr == 0))
        newpc = torch.where(promo, torch.where(pc == OWN_PAWN, OWN_QUEEN, OPP_QUEEN), pc)
        ep = pawn & (ff != tf) & (cap == 0)
        ep_sq = fr * 8 + tf
        castle = ((pc == OWN_KING) | (pc == OPP_KING)) & ((ff - tf).abs() == 2)
        kside = tf == 6
        r_from = fr * 8 + torch.where(kside, 7, 0)
        r_to = fr * 8 + torch.where(kside, 5, 3)
        nb = cur.clone()
        nb[ar, f] = 0
        nb[ar, t] = newpc
        nb[ar, ep_sq] = torch.where(ep, 0, nb[ar, ep_sq])
        rook = nb[ar, r_from]
        nb[ar, r_from] = torch.where(castle, 0, rook)
        nb[ar, r_to] = torch.where(castle, rook, nb[ar, r_to])
        cur = torch.where(ok[:, None], nb, cur)
        outs.append(cur)
        oks.append(ok)
    return torch.stack(outs, 1), torch.stack(oks, 1)
