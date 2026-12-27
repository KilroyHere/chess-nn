"""Sacrifices by static exchange evaluation, and the sound/unsound pairs of A13 (CPU, 4 processes, ~1-2 min).

    PYTHONPATH=. python tools/sacrifice_data.py experiments/interp/sacrifice_pairs.jsonl
"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
import chess, chess.engine, numpy as np
from pawn.board import cp_to_wp
from tools.hooked import Val, board_of, idx_of, splits

V = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 1000}


def see(bd, m):
    """Net material for the mover if both sides capture optimally on the to-square (pins ignored)."""
    us, to = bd.turn, m.to_square
    occ = bd.occupied & ~chess.BB_SQUARES[m.from_square] | chess.BB_SQUARES[to]
    cap = bd.piece_type_at(to)
    g0 = V[cap] if cap else 0
    if bd.is_en_passant(m):
        g0 = 1
        occ &= ~chess.BB_SQUARES[to + (-8 if us else 8)]
    on = bd.piece_type_at(m.from_square)
    if m.promotion:
        g0 += V[m.promotion] - 1
        on = m.promotion

    def best(side, occ, on):  # most `side` can gain by capturing the piece `on` now standing on `to`
        att = int(bd.attackers(side, to, chess.SquareSet(occ))) & occ & ~chess.BB_SQUARES[to]
        if not att:
            return 0
        s = min(chess.SquareSet(att), key=lambda q: V[bd.piece_type_at(q)])
        p = bd.piece_type_at(s)
        o2 = occ & ~chess.BB_SQUARES[s]
        if p == 6 and int(bd.attackers(not side, to, chess.SquareSet(o2))) & o2 & ~chess.BB_SQUARES[to]:
            return 0  # the king may not capture into an attack
        return max(0, V[on] - best(not side, o2, p))
    return g0 - best(not us, occ, on)


def is_sac(bd, m):
    return bd.piece_type_at(m.from_square) != 6 and see(bd, m) <= -1


def mv_of(bd, i):
    i = int(i)
    m = chess.Move(i // 64, i % 64)
    if bd.piece_type_at(m.from_square) == 1 and m.to_square >= 56:
        m.promotion = 5
    return m


def feats(bd, m):
    return {"see": see(bd, m), "check": bd.gives_check(m), "capture": bd.is_capture(m), "piece": bd.piece_type_at(m.from_square)}


def work(rows):
    val, eng, out = W["val"], chess.engine.SimpleEngine.popen_uci("/usr/games/stockfish"), []
    eng.configure({"Threads": 1, "Hash": 16})

    def wp(bd, m):
        bd.push(m)
        if bd.is_game_over():
            r = 1.0 if bd.is_checkmate() else 0.5
        else:
            s = eng.analyse(bd, chess.engine.Limit(depth=12))["score"].pov(not bd.turn)
            r = float(s.mate() > 0) if s.is_mate() else cp_to_wp(s.score())
        bd.pop()
        return r
    n_sac = 0
    for split, i in rows:
        bd = board_of(val.boards[i], val.aux[i])
        b = mv_of(bd, val.best(i))
        if not is_sac(bd, b):
            continue
        n_sac += 1
        fb = feats(bd, b)
        # other sacrifices, not among Stockfish's stored good lines
        c = [m for m in (mv_of(bd, j) for j in val.legal(i)) if m != b and is_sac(bd, m)]
        c.sort(key=lambda m: (abs(see(bd, m) - fb["see"]), bd.gives_check(m) != fb["check"], bd.is_capture(m) != fb["capture"], m.from_square != b.from_square, idx_of(m)))
        if not c:
            continue
        w0 = wp(bd, b)
        for m in c[:3]:
            w1 = wp(bd, m)
            if w0 - w1 >= 0.10:
                out.append({"row": int(i), "split": split, "fen": bd.fen(), "sound": idx_of(b), "unsound": idx_of(m), "wp_sound": round(w0, 3), "wp_unsound": round(w1, 3), "fs": fb, "fu": feats(bd, m)})
                break
    eng.quit()
    return n_sac, out


W = {}


def init():
    W["val"] = Val()


if __name__ == "__main__":
    t = chess.Board("4k3/8/8/3q4/8/8/3R4/3RK3 w - - 0 1"); assert see(t, chess.Move.from_uci("d2d5")) == 9
    t = chess.Board("3rk3/8/8/3p4/8/8/3R4/3QK3 w - - 0 1"); assert see(t, chess.Move.from_uci("d2d5")) == 1 - 5 + 5  # RxP RxR QxR: +1
    t = chess.Board("3rk3/8/8/3p4/8/8/3R4/4K3 w - - 0 1"); assert see(t, chess.Move.from_uci("d2d5")) == -4
    t = chess.Board("3qk3/8/8/8/8/8/8/3QK3 w - - 0 1"); assert see(t, chess.Move.from_uci("d1d8")) == 0  # even trade
    t = chess.Board("4k3/8/2p5/8/8/8/8/3RK3 w - - 0 1"); assert see(t, chess.Move.from_uci("d1d5")) == -5
    t0 = time.time()
    sp = splits(len(Val()))
    rows = [("dev", i) for i in sp["dev"]] + [("test", i) for i in sp["test"]]
    np.random.default_rng(0).shuffle(rows)
    rows = [(s, int(i)) for s, i in rows]
    with ProcessPoolExecutor(4, initializer=init) as ex:
        R = list(ex.map(work, [rows[k::32] for k in range(32)]))
    out = sorted([x for r in R for x in r[1]], key=lambda x: x["row"])
    open(sys.argv[1], "w").write("".join(json.dumps(x) + "\n" for x in out))
    print("best move is a sacrifice in", sum(r[0] for r in R), "of", len(rows), "| pairs", len(out), {s: sum(x["split"] == s for x in out) for s in ("dev", "test")}, f"| {time.time() - t0:.0f}s")
    d = np.array([[x["fs"][k] == x["fu"][k] for k in ("see", "check", "capture", "piece")] for x in out]).mean(0)
    print("matched on see/check/capture/piece:", d.round(2), "mean SEE sound/unsound", np.mean([x["fs"]["see"] for x in out]), np.mean([x["fu"]["see"] for x in out]))
