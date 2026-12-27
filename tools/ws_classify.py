"""Categories of the 9M's bad moves (output of tools/ws_diagnose.py), most specific first."""
import collections
import json
import sys

import chess

V = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 100}


def see_sq(b, sq):
    """Best material the side to move can win by captures on sq (0 if none pays)."""
    best = None
    for m in b.generate_legal_captures(to_mask=chess.BB_SQUARES[sq]):
        v = V[b.piece_type_at(m.from_square)]
        if best is None or v < best[0]:
            best = (v, m)
    if best is None:
        return 0
    gain = 1 if b.is_en_passant(best[1]) else V[b.piece_type_at(sq)]
    b.push(best[1])
    r = gain - see_sq(b, sq)
    b.pop()
    return max(0, r)


def category(r):
    b = chess.Board(r["fen"])
    g, m = chess.Move.from_uci(r["best"]), chess.Move.from_uci(r["move"])
    b.push(g); mate1 = b.is_checkmate(); b.pop()
    if mate1:
        return "missed mate in 1"
    if r["mate_for"] and r["mate_for"] > 0:
        return "missed longer mate"
    win_g = (V[b.piece_type_at(g.to_square)] if b.piece_at(g.to_square) else 0)
    b.push(g); win_g -= see_sq(b, g.to_square); b.pop()
    b.push(m)
    if r["mate_against"] and r["mate_against"] < 0:
        return "walks into mate"
    if see_sq(b, m.to_square) > (V[chess.Board(r["fen"]).piece_type_at(m.to_square)] if chess.Board(r["fen"]).piece_at(m.to_square) else 0):
        return "moved piece hangs on its new square"
    hang = max([see_sq(b, s) for s in chess.SquareSet(b.occupied_co[not b.turn]) if s != m.to_square] or [0])
    if hang >= 2:
        return "leaves another piece hanging"
    if win_g >= 2:
        return "missed a simple material win"
    if len(r["pv"]) > 1:
        rep = chess.Move.from_uci(r["pv"][1])
        if b.gives_check(rep):
            return "refuted by a check"
        if b.is_capture(rep):
            return "refuted by another capture"
    return "refuted by a quiet move"


if __name__ == "__main__":
    rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
    n, loss = collections.Counter(), collections.Counter()
    tot = sum(r["loss"] for r in rows)
    for r in rows:
        c = category(r)
        n[c] += 1
        loss[c] += r["loss"]
    print(len(rows), "bad moves, total loss", round(tot, 1))
    for c, l in loss.most_common():
        print(f"{c:40s} {n[c]:4d}  {l / tot:6.1%} of the loss, mean {l / n[c]:.2f}")
