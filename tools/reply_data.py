"""Minimal edits that switch the opponent's refutation off (A14). Stockfish 16, 4 processes.

    PYTHONPATH=. python tools/reply_data.py experiments/interp/reply_edits.jsonl <first> <count>
"""
import json, sys, time, zlib
from concurrent.futures import ProcessPoolExecutor
import chess, chess.engine, numpy as np, torch
from pawn.board import cp_to_wp
from tools.hooked import Hooked, Val, board_of, idx_of, splits
from tools.sacrifice_data import mv_of, see

W = {}
def init():
    W["e"] = chess.engine.SimpleEngine.popen_uci("/usr/games/stockfish"); W["e"].configure({"Threads": 1, "Hash": 32})

def chunk(jobs):
    init()
    try: return [x for j in jobs for x in work(j)]
    finally: W["e"].quit()

def ev(bd, m, depth=10):
    """(win probability for the mover after m, best reply)"""
    bd = bd.copy(stack=False); bd.push(m)
    if bd.is_game_over(): return (1. if bd.is_checkmate() else .5), None
    i = W["e"].analyse(bd, chess.engine.Limit(depth=depth)); s = i["score"].pov(not bd.turn)
    return (float(s.mate() > 0) if s.is_mate() else cp_to_wp(s.score())), i["pv"][0]

def without(bd, m, r, depth):
    """win probability for the mover after m if the opponent could not answer r"""
    bd = bd.copy(stack=False); bd.push(m); o = [x for x in bd.legal_moves if x != r]
    if not o: return None
    s = W["e"].analyse(bd, chess.engine.Limit(depth=depth), root_moves=o)["score"].pov(not bd.turn)
    return float(s.mate() > 0) if s.is_mate() else cp_to_wp(s.score())

def work(job):
    row, fen, b, tops = job; bd = chess.Board(fen); B = mv_of(bd, b); wB = ev(bd, B)[0]; rng = np.random.default_rng(row); out = []
    for t in tops:
        M = mv_of(bd, t); wM, R = ev(bd, M)
        if wB - wM < .15 or R is None: continue
        static = R.to_square == M.to_square; s0 = see(bd, M)
        if not static and s0 < 0: continue
        free_w = without(bd, M, R, 8)  # R must be the only real refutation
        if free_w is None or free_w - wM < .12: continue
        used = {M.from_square, M.to_square, R.from_square, R.to_square, B.from_square, B.to_square}
        X = [q for q, p in bd.piece_map().items() if p.piece_type != 6 and q not in used]; ok = None
        path = chess.SquareSet.between(R.from_square, R.to_square); hot = {R.from_square, R.to_square}
        after = bd.copy(stack=False); after.push(M); sup = after.attackers(False, R.to_square)
        free = [q for q in chess.SQUARES if bd.piece_at(q) is None and q not in used]; cand = []
        def put(x, q):
            """the edited board if every constraint that needs no engine holds"""
            if chess.square_distance(x, q) > 3: return None
            p = bd.piece_at(x)
            if p.piece_type == 1 and chess.square_rank(q) in (0, 7): return None
            e = bd.copy(stack=False); e.remove_piece_at(x); e.set_piece_at(q, p)
            if not e.is_valid() or e.is_check() != bd.is_check() or M not in e.legal_moves or B not in e.legal_moves: return None
            if e.gives_check(M) != bd.gives_check(M) or (not static and see(e, M) != s0): return None
            return e
        for x in X:  # likely rescues first: block R's path, guard its target or hit its piece, take away its support
            own = bd.color_at(x)
            for q in free:
                pr = 3 * (q in path)
                if own and not pr:
                    e = bd.copy(stack=False); p = e.remove_piece_at(x); e.set_piece_at(q, p); pr = 2 * bool(set(e.attacks(q)) & hot) * (not set(bd.attacks(x)) & hot)
                elif not own and x in sup and not pr: pr = 1
                if pr: cand.append((pr + rng.random(), x, q))
        cand.sort(reverse=True); seen = {}; n_ = 0
        for _, x, q in cand:
            if n_ >= 8 or seen.get(x, 0) >= 3: continue
            e = put(x, q)
            if e is None: continue
            n_ += 1; seen[x] = seen.get(x, 0) + 1; w, _r = ev(e, M, 8)
            if w - wM < .12 or w > free_w + .06 or (w - wM) - (ev(e, B, 8)[0] - wB) < .15: continue
            res, con = [(q, e)], []; c = [z for z in free if z != q]; rng.shuffle(c); k = 0
            for z in c:
                if k >= 6: break
                e = put(x, z)
                if e is None: continue
                k += 1; w, r = ev(e, M, 8)
                if abs(w - wM) < .06 and r == R and abs((w - wM) - (ev(e, B, 8)[0] - wB)) < .04: con.append((z, e)); break
            if res and con:
                # confirm at greater depth
                (qr, er), (qc, ec) = res[0], con[0]; f = lambda e: (ev(e, M, 13), ev(e, B, 13)[0]); (o, ob), (r1, rb), (c1, cb) = f(bd), f(er), f(ec)
                dr, dc = (r1[0] - rb) - (o[0] - ob), (c1[0] - cb) - (o[0] - ob)
                fw = without(bd, M, R, 13)
                if o[1] == R and ob - o[0] >= .15 and fw - o[0] >= .12 and r1[0] <= fw + .06 and dr >= .15 and abs(dc) < .04 and c1[1] == R:
                    n = bd.copy(stack=False); pre = None
                    if not bd.is_check(): n.push(chess.Move.null()); n = chess.Board(n.fen()); pre = n.is_valid() and W["e"].play(n, chess.engine.Limit(depth=10)).move == R
                    ok = {"row": row, "class": "static" if static else "reply", "fen": fen, "rescue": er.fen(), "control": ec.fen(), "M": idx_of(M), "B": idx_of(B), "R": idx_of(R), "x": int(x), "xr": int(qr), "xc": int(qc),
                          "X": bd.piece_at(x).symbol(), "how": "block" if qr in path else ("guard" if bd.color_at(x) else "support"), "wp": [round(v, 3) for v in (o[0], r1[0], c1[0], fw)], "loss": round(ob - o[0], 3), "d_rescue": round(dr, 3), "d_control": round(dc, 3), "reply_is_standing_threat": pre, "see": s0}
                    break
        if ok: out.append(ok); break
    return out

if __name__ == "__main__":
    t0 = time.time(); val = Val(); rows = np.random.default_rng(14).permutation(splits(len(val))["dev"][5000:])[int(sys.argv[2]):int(sys.argv[2]) + int(sys.argv[3])]
    torch.set_num_threads(4); hk = Hooked("weights/n9_full_ema"); pol, _ = hk.batched(*val.tensors(rows)); jobs = []
    for k, i in enumerate(rows):
        g = val.legal(i); b = val.best(i); o = [int(g[j]) for j in torch.argsort(-pol[k, g]).tolist() if g[j] != b][:5]
        jobs.append((int(i), board_of(val.boards[i], val.aux[i]).fen(), b, o))
    with ProcessPoolExecutor(4) as ex: R = [x for r in ex.map(chunk, [jobs[k::16] for k in range(16)]) for x in r]
    open(sys.argv[1], "a").write("".join(json.dumps(x) + "\n" for x in R))
    print(len(rows), "positions,", {c: sum(x["class"] == c for x in R) for c in ("reply", "static")}, f"{time.time() - t0:.0f}s")
