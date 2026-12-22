"""The world-model targets (pt/world.py) against python-chess (DIFF20 check 1).

    python -m tests.test_world [shard] [n_positions] [pvs]

Each encoded position is rebuilt as a python-chess board in the model's frame (the side to move is white,
so root-frame squares are real squares), the line's moves are pushed, and every resulting position is
encoded back to the root frame (pawn.board.encode_fen with white to move) and compared square by square
with apply_moves. Lines in prep.py shards are legal by construction (prep stops at the first illegal move),
so every comparison must match; the test also checks that apply_moves marks the plies after a -1 as not ok.
"""

import sys

import chess
import numpy as np
import torch

from pawn.board import encode_fen
from pt.world import apply_moves

SYM = " PNBRQKpnbrqk"


def to_board(pieces, aux):
    """Root-frame encoding -> python-chess board with the root side as white, to move."""
    b = chess.Board(None)
    for sq, p in enumerate(pieces):
        if p:
            b.set_piece_at(sq, chess.Piece.from_symbol(SYM[p]))
    c, e = int(aux[0]), int(aux[1])
    rights = "".join(s for bit, s in zip((1, 2, 4, 8), "KQkq") if c & bit) or "-"
    ep = "-" if e == 0 else chr(ord("a") + e - 1) + "6"
    return chess.Board(b.board_fen() + f" w {rights} {ep} 0 1")


def root_frame(board):
    """Encode a position in the root frame (white = root side), whoever is to move."""
    parts = board.fen().split()
    parts[1] = "w"
    return encode_fen(" ".join(parts))[0]


def rest_legal(board, f, t, promo, rest):
    """Is the line still legal after f-t promoting to `promo` (later promotions taken as queens)?"""
    b = board.copy(stack=False)
    for mv in [chess.Move(f, t, promo)] + [None] * len(rest):
        if mv is None:
            idx = int(rest[0])
            rest = rest[1:]
            if idx < 0:
                break
            ff, tt = divmod(idx, 64)
            pc = b.piece_at(ff)
            q = chess.QUEEN if pc and pc.piece_type == chess.PAWN and chess.square_rank(tt) in (0, 7) else None
            mv = chess.Move(ff, tt, q)
        if mv not in b.legal_moves:
            return False
        b.push(mv)
    return True


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/lichess_l/val.npz"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    pvs = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    plies = 3
    z = np.load(path)
    boards, aux, lines = z["boards"][:n].astype(np.int64), z["aux"][:n].astype(np.int64), z["lines"][:n].astype(np.int64)
    stats = dict(lines=0, plies=0, squares_bad=0, capture=0, castle=0, ep=0, promo=0, under_promo_ambiguous=0, early_end=0)
    for p in range(pvs):
        fut, ok = apply_moves(torch.from_numpy(boards), torch.from_numpy(lines[:, p]), plies)
        fut, ok = fut.numpy(), ok.numpy()
        for i in range(n):
            if lines[i, p, 0] < 0:
                assert not ok[i].any()
                continue
            b = to_board(boards[i], aux[i])
            assert (root_frame(b) == boards[i]).all(), i
            stats["lines"] += 1
            for k in range(plies):
                mv_i = lines[i, p, k]
                if mv_i < 0:
                    assert not ok[i, k:].any(), (i, p, k)
                    stats["early_end"] += 1
                    break
                f, t = divmod(int(mv_i), 64)
                pc = b.piece_at(f)
                promo = chess.QUEEN if pc and pc.piece_type == chess.PAWN and chess.square_rank(t) in (0, 7) else None
                if promo and not rest_legal(b, f, t, chess.QUEEN, lines[i, p, k + 1 : plies]):
                    # an under-promotion: from/to indices cannot say which piece, apply_moves assumes a queen
                    stats["under_promo_ambiguous"] += 1
                    break
                mv = chess.Move(f, t, promo)
                assert mv in b.legal_moves, (i, p, k, b.fen(), mv)
                stats["capture"] += b.is_capture(mv)
                stats["castle"] += b.is_castling(mv)
                stats["ep"] += b.is_en_passant(mv)
                stats["promo"] += promo is not None
                b.push(mv)
                assert ok[i, k], (i, p, k)
                bad = int((root_frame(b) != fut[i, k]).sum())
                stats["squares_bad"] += bad
                stats["plies"] += 1
                if bad:
                    print("MISMATCH", i, p, k, b.fen(), fut[i, k].reshape(8, 8)[::-1])
    print(stats)
    assert stats["squares_bad"] == 0
    # illegal-looking moves are flagged: a move from an empty square, and the opponent moving our piece
    bd = torch.from_numpy(boards[:1]).repeat(2, 1)
    empty = int((bd[0] == 0).nonzero()[0, 0])
    own_sq = int(((bd[0] >= 1) & (bd[0] <= 6)).nonzero()[0, 0])
    line = torch.tensor([[empty * 64 + empty, 0, 0], [int(lines[0, 0, 0]), own_sq * 64 + empty, 0]])
    _, ok = apply_moves(bd, line, 2)
    assert not ok[0].any() and ok[1, 0] and not ok[1, 1], ok
    print(f"ok: {stats['plies']} plies on {stats['lines']} lines match python-chess on every square")


if __name__ == "__main__":
    main()
