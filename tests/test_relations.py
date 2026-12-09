"""pt.relations against python-chess on random game positions: attacks, visibility, x-rays by blocker colour,
and that every absolutely pinned piece sits on an x-ray (enemy slider -> our king, blocker ours).

    python -m tests.test_relations
"""
import random

import chess
import numpy as np
import torch

from pawn.board import encode_fen
from pt.relations import NAMES, relations

I = {n: k for k, n in enumerate(NAMES)}


def positions(n, seed=0):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        b = chess.Board()
        for _ in range(rng.randrange(4, 80)):
            mv = list(b.legal_moves)
            if not mv:
                break
            b.push(rng.choice(mv))
        if not b.is_game_over():
            out.append(b.copy())
    return out


def main():
    boards = positions(400)
    enc = torch.tensor(np.stack([encode_fen(b.fen())[0] for b in boards]).astype(np.int64))
    rel = relations(enc)
    n_att = n_pin = 0
    for k, b in enumerate(boards):
        flip = b.turn == chess.BLACK
        sq = lambda s: s ^ 56 if flip else s  # python-chess square -> model frame
        between = lambda a, c: chess.SquareSet(chess.between(a, c))
        for a in chess.SQUARES:
            pa = b.piece_at(a)
            for c in chess.SQUARES:
                if a == c:
                    continue
                i, j = sq(a), sq(c)
                # attacks: the piece on a attacks c (python-chess attacks include defended squares)
                want = pa is not None and c in b.attacks(a)
                assert bool(rel[k, I["attacks"], i, j]) == want, (b.fen(), a, c, "attacks")
                assert bool(rel[k, I["attacked_by"], j, i]) == want
                n_att += want
                on_line = chess.square_file(a) == chess.square_file(c) or chess.square_rank(a) == chess.square_rank(c)
                on_diag = abs(chess.square_file(a) - chess.square_file(c)) == abs(chess.square_rank(a) - chess.square_rank(c))
                if not (on_line or on_diag):
                    continue
                occ = [s for s in between(a, c) if b.piece_at(s)]
                kind = "orth" if on_line else "diag"
                assert bool(rel[k, I[f"{kind}_vis"], i, j]) == (len(occ) == 0)
                mine = len(occ) == 1 and b.piece_at(occ[0]).color == b.turn
                theirs = len(occ) == 1 and b.piece_at(occ[0]).color != b.turn
                assert bool(rel[k, I[f"{kind}_xray_own"], i, j]) == mine, (b.fen(), a, c, "xray own")
                assert bool(rel[k, I[f"{kind}_xray_opp"], i, j]) == theirs, (b.fen(), a, c, "xray opp")
        king = b.king(b.turn)
        for s in chess.SQUARES:
            if b.piece_at(s) and b.piece_at(s).color == b.turn and s != king and b.is_pinned(b.turn, s):
                # the enemy slider behind the pinned piece, on the line through our king
                pinner = next(p for p in b.attackers(not b.turn, s) if s in between(p, king))
                kind = "orth" if chess.square_file(pinner) == chess.square_file(king) or chess.square_rank(pinner) == chess.square_rank(king) else "diag"
                assert bool(rel[k, I[f"{kind}_xray_own"], sq(pinner), sq(king)]), (b.fen(), s, "pin")
                n_pin += 1
    print(f"ok: {len(boards)} positions, {n_att} attack pairs, {n_pin} pins")


if __name__ == "__main__":
    main()
