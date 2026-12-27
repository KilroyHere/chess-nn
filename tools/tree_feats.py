"""Chess facts used as split variables by the distilled trees (experiments/trees), and one-piece edits.

    square_facts(boards, aux) -> (N, 64, F) float32, names     facts about each square (question A), vectorised
    move_facts(chess.Board)   -> move indices, (M, G) float32  facts about each legal move (question B)
    remove_piece(boards, rng) -> edited boards, the square cleared (-1 where no legal edit was found)

Side-to-move frame throughout: "our" = side to move, moving up the board. `python tools/tree_feats.py` checks the
vectorised facts against python-chess.
"""
import chess
import numpy as np
import torch

from pt.relations import geometry, relations

G = geometry()
KIND = ["pawn", "knight", "bishop", "rook", "queen", "king"]
VAL = np.array([0, 1, 3, 3, 5, 9, 0, 1, 3, 3, 5, 9, 0], np.float32)
AVAL = np.array([0, 1, 3, 3, 5, 9, 100, 1, 3, 3, 5, 9, 100], np.float32)  # as an attacker: the king is never given up
R_, F_ = np.arange(64) // 8, np.arange(64) % 8
CHEB = np.maximum(abs(R_[:, None] - R_[None]), abs(F_[:, None] - F_[None])).astype(np.float32)


def _sorted_attackers(att, val, side):
    """(N,64,8) values of the side's attackers of each square, cheapest first, inf = none."""
    v = np.where(att & side[:, :, None], val[:, :, None], np.inf)
    return np.sort(v, 1)[:, :8].transpose(0, 2, 1)


def _see(target, first, second):
    """Result of the best capture sequence on a square for the side that moves first (no x-rays), 0 if it has no attacker."""
    N = target.shape
    gain = np.zeros((16,) + N, np.float32)
    alive = np.isfinite(first[..., 0])
    gain[0] = np.where(alive, target, 0)
    on = np.where(alive, first[..., 0], 0)
    depth = np.where(alive, 1, 0)
    for d in range(1, 15):
        s, j = (second, d // 2) if d % 2 else (first, d // 2)
        if j >= 8:
            break
        ok = alive & np.isfinite(s[..., j])
        # the king may not capture while the other side still has an attacker
        o, oj = (first, d // 2 + 1) if d % 2 else (second, d // 2)
        if oj < 8:
            ok &= ~((s[..., j] == 100) & np.isfinite(o[..., oj]))
        gain[d] = np.where(ok, on - gain[d - 1], 0)
        on = np.where(ok, s[..., j], on)
        depth = np.where(ok, d + 1, depth)
        alive = ok
    for d in range(14, 0, -1):
        m = depth > d
        gain[d - 1] = np.where(m, -np.maximum(-gain[d - 1], gain[d]), gain[d - 1])
    return gain[0]


def square_facts(boards, aux, bs=1000):
    if len(boards) > bs:
        P = [square_facts(boards[i:i + bs], aux[i:i + bs]) for i in range(0, len(boards), bs)]
        return np.concatenate([p[0] for p in P]), P[0][1]
    b = np.asarray(boards)
    N = len(b)
    rel = relations(torch.tensor(b), G).numpy()
    att, own, opp = rel[:, 8], (b >= 1) & (b <= 6), b >= 7
    X, names = [], []

    def add(n, x):
        names.append(n)
        X.append(np.broadcast_to(np.asarray(x, np.float32), (N, 64)))
    for p in range(1, 13):
        add(f"{'our' if p < 7 else 'their'} {KIND[(p - 1) % 6]} stands here", b == p)
    add("empty", b == 0), add("our piece here", own), add("their piece here", opp)
    n_piece = len(names)
    reach = {}
    pad = lambda x, d: np.pad(x, ((0, 0), (max(d, 0), max(-d, 0))))[:, max(-d, 0):max(-d, 0) + 64]  # content of square s-d
    e = b == 0
    for w, side, off, d, start in (("our", own, 0, 8, R_ == 3), ("their", opp, 6, -8, R_ == 4)):
        not_mine = ~side
        push1 = pad(b == 1 + off, d) & e
        push2 = pad(pad(b == 1 + off, d) & e, d) & e & start
        reach[w, 0] = (push1 | push2)
        add(f"{w} pawn can push here", reach[w, 0])
        for k in range(6):
            n = (att & (b == k + 1 + off)[:, :, None]).sum(1)
            add(f"{w} {KIND[k]}s attacking or defending", n)
            r = (n > 0) & ((opp if w == "our" else own) if k == 0 else not_mine)
            reach[w, k + (1 if k == 0 else 0)] = r if k else r | push1 | push2
            add(f"{w} {KIND[k]} can {'capture' if k == 0 else 'move'} here", r)
    v = AVAL[b]
    ao, at = _sorted_attackers(att, v, own), _sorted_attackers(att, v, opp)
    no, nt = (att & own[:, :, None]).sum(1), (att & opp[:, :, None]).sum(1)
    c = lambda a: np.where(np.isfinite(a[..., 0]), np.minimum(a[..., 0], 10), 11)
    add("number of our attackers", no), add("number of their attackers", nt), add("attackers: ours minus theirs", no - nt)
    add("our cheapest attacker", c(ao)), add("their cheapest attacker", c(at))
    add("we win by capturing here", np.where(opp & (b != 12), np.maximum(_see(VAL[b], ao, at), 0), 0))
    add("they win by capturing here", np.where(own & (b != 6), np.maximum(_see(VAL[b], at, ao), 0), 0))
    add("value of the piece here", VAL[b])
    kingo, kingt = (b == 6).argmax(1), (b == 12).argmax(1)
    add("distance to our king", CHEB[kingo]), add("distance to their king", CHEB[kingt])
    btw = G[6].numpy().astype(bool)
    for w, side_id, king, x_o, x_d, sl in (("our", own, kingo, 2, 4, 6), ("their", opp, kingt, 3, 5, 0)):
        # the blocker is "ours" for our king (rel 2/4), "theirs" for their king (3/5); the pinning slider is the other side's
        i = np.arange(N)
        s_o = rel[i, x_o, :, king] & np.isin(b, [4 + sl, 5 + sl])
        s_d = rel[i, x_d, :, king] & np.isin(b, [3 + sl, 5 + sl])
        lines = btw[(np.arange(64)[None] * 64 + king[:, None])]  # (N,64,64)
        add(f"{w} piece here is pinned", ((s_o | s_d)[:, :, None] & lines).any(1) & side_id)
    add("moves of the piece here", (att & ~np.where(own[:, :, None], own[:, None], opp[:, None])).sum(2) * (b > 0))
    enemy = np.where(own[:, :, None], opp[:, None], own[:, None])
    tv = np.where(att & enemy, np.where(np.isin(b, [6, 12]), 10, VAL[b])[:, None], 0).max(2)
    add("best target the piece here attacks", tv)
    vis = {2: rel[:, 6], 3: rel[:, 1], 4: rel[:, 0], 5: rel[:, 0] | rel[:, 1]}
    for w, king, foe in (("our", kingt, opp), ("their", kingo, own)):
        chk, thr = np.zeros((N, 64), bool), np.zeros((N, 64), np.float32)
        fv = np.where(foe, np.where(np.isin(b, [6, 12]), 10, VAL[b]), 0)
        for k in (2, 3, 4, 5):
            r = reach[w, k]
            chk |= r & vis[k][np.arange(N), :, king]
            thr = np.maximum(thr, np.where(r, (vis[k] * fv[:, None]).max(2), 0))
        add(f"{w} piece can check from here", chk), add(f"best target {w} piece would attack from here", thr)
    add("rank (1 = our side)", R_ + 1), add("file (a = 1)", F_ + 1), add("distance from centre", np.maximum(abs(R_ - 3.5), abs(F_ - 3.5)))
    add("distance from the edge files", np.minimum(F_, 7 - F_)), add("light square", (R_ + F_) % 2)
    g = lambda x: np.asarray(x)[:, None]
    mo, mt = (VAL[b] * own).sum(1), (VAL[b] * opp).sum(1)
    add("material: ours minus theirs", g(mo - mt)), add("total material", g(mo + mt)), add("number of pieces", g((b > 0).sum(1)))
    add("we are in check", g(nt[np.arange(N), kingo] > 0))
    add("we can castle", g(np.asarray(aux)[:, 0] & 3)), add("they can castle", g(np.asarray(aux)[:, 0] >> 2 & 3))
    return np.stack(X, -1), names


N_PIECE_FACTS = 15  # the first 15 square facts say only what stands on the square

PV = {None: 0, 1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}


def see_move(bd, m):
    """Static exchange evaluation of a move, x-rays included (pawn 1, knight/bishop 3, rook 5, queen 9)."""
    t = m.to_square
    occ = bd.occupied & ~(1 << m.from_square)
    gain = [PV[bd.piece_type_at(t)] if not bd.is_en_passant(m) else 1]
    on = PV[bd.piece_type_at(m.from_square)] or 100
    if m.promotion:
        gain[0] += 8
        on = 9
    if bd.is_en_passant(m):
        occ &= ~(1 << (t - 8 if bd.turn else t + 8))
    side = not bd.turn
    while True:
        a = bd.attackers_mask(side, t, occ) & occ
        if not a:
            break
        for pt in range(1, 7):
            x = a & bd.pieces_mask(pt, side)
            if x:
                break
        if pt == 6 and bd.attackers_mask(not side, t, occ) & occ & ~(1 << t):
            break
        gain.append(on - gain[-1])
        on = PV[pt] or 100
        occ &= ~(x & -x)
        side = not side
    for i in range(len(gain) - 1, 0, -1):
        gain[i - 1] = -max(-gain[i - 1], gain[i])
    return gain[0]


MOVE_NAMES = (["moves a " + k for k in KIND] + ["value of the moving piece", "value captured", "exchange result (SEE)", "loses material (SEE < 0)", "gives check",
              "checkmate", "castles", "promotes", "destination attacked by their pawn", "attackers of destination: theirs", "defenders of destination: ours",
              "piece is in danger where it stands", "material at risk where it stands", "piece is attacked by something cheaper", "best enemy target after the move",
              "best safe threat after the move", "attacks their queen or king after", "our pieces newly left in danger", "most valuable piece we leave in danger", "saves another piece from danger",
              "gain in mobility of the piece", "their mobility after the move", "to rank", "from rank", "to file distance from edge", "distance from centre: change", "forward steps",
              "distance to their king after", "change in distance to their king", "piece leaves its back rank", "opens a line for our rook or queen", "passed pawn move", "we are in check",
              "number of legal moves", "best exchange available (any move)", "gain below the best exchange", "most material we have in danger", "material: ours minus theirs", "total material",
              "recaptures or trades equal", "pawn storm or shield near a king"])


def _danger(bd, side):
    """Material each piece of `side` would lose if the other side could capture it now: {square: loss > 0}."""
    out, x = {}, bd.copy(stack=False)
    x.turn, x.ep_square = (not side), None
    for s in chess.scan_forward(bd.occupied_co[side] & ~bd.kings):
        best = 0
        for a in chess.scan_forward(bd.attackers_mask(not side, s)):
            best = max(best, see_move(x, chess.Move(a, s)))
        if best > 0:
            out[s] = best
    return out


def move_facts(bd):
    """Facts for each legal move (queen promotions only) of a White-to-move board."""
    mv = [m for m in bd.legal_moves if not m.promotion or m.promotion == 5]
    dang = _danger(bd, True)
    ek, chk = bd.king(False), bd.is_check()
    pv = lambda s: PV[bd.piece_type_at(s)]
    mat = [sum(PV[p] * chess.popcount(bd.pieces_mask(p, c)) for p in range(1, 6)) for c in (True, False)]
    sees = [see_move(bd, m) for m in mv]
    bs, cen = max(sees, default=0), lambda s: max(abs(R_[s] - 3.5), abs(F_[s] - 3.5))
    X = np.zeros((len(mv), len(MOVE_NAMES)), np.float32)
    maxd = max(dang.values(), default=0)
    for i, m in enumerate(mv):
        f, t, k = m.from_square, m.to_square, bd.piece_type_at(m.from_square)
        v, cap = PV[k], 1 if bd.is_en_passant(m) else pv(t)
        n = bd.copy(stack=False)
        c = bd.gives_check(m)
        n.push(m)
        nd = _danger(n, True)
        att = n.attacks_mask(t) & n.occupied_co[False]
        tg = [10 if n.piece_type_at(s) == 6 else PV[n.piece_type_at(s)] for s in chess.scan_forward(att)]
        safe = [g - (0 if not n.attackers_mask(False, s) else v) for g, s in zip(tg, chess.scan_forward(att))]
        others = {s: x for s, x in nd.items() if s not in dang and s != t}
        lines = 0
        for s in chess.scan_forward((bd.rooks | bd.queens) & bd.occupied_co[True] & ~(1 << f)):
            lines += chess.popcount(n.attacks_mask(s)) - chess.popcount(bd.attacks_mask(s)) if n.piece_type_at(s) else 0
        passed = k == 1 and not any(n.piece_type_at(s) == 1 and abs(F_[s] - F_[t]) <= 1 and R_[s] > R_[t] for s in chess.scan_forward(n.pawns & n.occupied_co[False]))
        cheaper = any((PV[bd.piece_type_at(s)] or 100) < v for s in chess.scan_forward(bd.attackers_mask(False, f)))
        X[i] = ([k == j for j in range(1, 7)] + [v, cap, sees[i], sees[i] < 0, c, c and n.is_checkmate(), bd.is_castling(m), m.promotion is not None,
                bool(bd.attackers_mask(False, t) & bd.pawns), chess.popcount(bd.attackers_mask(False, t)), chess.popcount(n.attackers_mask(True, t)),
                f in dang, dang.get(f, 0), cheaper, max(tg, default=0), max(safe, default=0) if sees[i] >= 0 else 0, any(g >= 9 for g in tg), len(others), max(others.values(), default=0),
                sum(1 for s in dang if s != f and s not in nd), chess.popcount(n.attacks_mask(t) & ~n.occupied_co[True]) - chess.popcount(bd.attacks_mask(f) & ~bd.occupied_co[True]),
                n.legal_moves.count(), R_[t] + 1, R_[f] + 1, min(F_[t], 7 - F_[t]), cen(t) - cen(f), R_[t] - R_[f], CHEB[t, ek], CHEB[t, ek] - CHEB[f, ek], R_[f] == 0 and k in (2, 3, 4, 5),
                lines, passed, chk, len(mv), bs, bs - sees[i], maxd, mat[0] - mat[1], sum(mat), cap > 0 and sees[i] == 0, k == 1 and min(CHEB[t, ek], CHEB[t, bd.king(True)]) <= 2])
    return np.array([m.from_square * 64 + m.to_square for m in mv]), X


def remove_piece(boards, aux, rng):
    """One random non-king piece off each board, keeping the position legal. Castling rights that lose their rook are cleared."""
    from tools.hooked import board_of
    B, A, sq = boards.copy(), aux.copy(), np.full(len(boards), -1)
    for i in range(len(B)):
        for s in rng.permutation(np.flatnonzero((B[i] > 0) & (B[i] != 6) & (B[i] != 12))):
            b, a = B[i].copy(), A[i].copy()
            b[s], a[1] = 0, 0
            for bit, r in ((1, 7), (2, 0), (4, 63), (8, 56)):
                if s == r:
                    a[0] &= ~bit
            bd = board_of(b, a)
            if bd.is_valid() and any(bd.legal_moves):
                B[i], A[i], sq[i] = b, a, s
                break
    return B, A, sq


if __name__ == "__main__":
    from tools.hooked import Val, board_of, splits
    v = Val()
    r = splits(len(v))["dev"][:300]
    X, n = square_facts(v.boards[r], v.aux[r])
    D = {k: j for j, k in enumerate(n)}
    assert all("here" in k or k == "empty" for k in n[:N_PIECE_FACTS])
    bad = dict(reach=0, pin=0, see=0)
    tot = 0
    for q, i in enumerate(r):
        bd = board_of(v.boards[i], v.aux[i])
        for c, w in ((True, "our"), (False, "their")):
            T = np.zeros((64, 7), bool)
            x = bd.copy(stack=False)
            x.turn, x.ep_square = c, None
            for m in x.pseudo_legal_moves:
                p = x.piece_type_at(m.from_square)
                if not x.is_castling(m):
                    T[m.to_square, 0 if p == 1 and not x.is_capture(m) else p] = True
            for j, nm in enumerate([f"{w} pawn can push here"] + [f"{w} {k} can {'capture' if k == 'pawn' else 'move'} here" for k in KIND]):
                bad["reach"] += int((T[:, j] != (X[q, :, D[nm]] > 0)).sum())
            dg = _danger(bd, c)
            nm = "they win by capturing here" if c else "we win by capturing here"
            for s in chess.scan_forward(bd.occupied_co[c] & ~bd.kings):
                bad["pin"] += bd.is_pinned(c, s) != bool(X[q, s, D[f"{w} piece here is pinned"]])
                bad["see"] += dg.get(s, 0) != X[q, s, D[nm]]
                tot += 1
        idx, M = move_facts(bd)
        assert set(idx) == set(v.legal(i)) and M.shape[1] == len(MOVE_NAMES)
    print(len(n), "square facts,", len(MOVE_NAMES), "move facts; mismatches with python-chess:", bad, "of", tot, "pieces (see: the fast version ignores x-rays)")
