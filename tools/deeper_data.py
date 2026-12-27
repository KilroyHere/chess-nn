"""A15b: fresh cases built around a 'deeper' same-piece twin (positions not used in A14/A15). Stockfish 16, 4 processes.

    PYTHONPATH=. python tools/deeper_data.py experiments/interp/deeper_twins.jsonl <first> <count>
"""
import asyncio, json, sys, time
from concurrent.futures import ProcessPoolExecutor
import chess, chess.engine, numpy as np, torch
import tools.reply_data as rd
from tools.hooked import Hooked, Val, board_of, idx_of, splits
from tools.reply_data import ev, without
from tools.reply_strict import threat
from tools.sacrifice_data import mv_of, see
from tools.twin_data import geometric

def work(job):
    row, fen, b, tops = job; bd = chess.Board(fen); rng = np.random.default_rng(row)
    for t in tops:
        M = mv_of(bd, t); s0 = see(bd, M)
        if s0 < 0: continue
        sib = [m for m in bd.legal_moves if m.from_square == M.from_square and m != M and m.promotion in (None, 5) and see(bd, m) >= 0]
        if not sib: continue
        wM, R = ev(bd, M, 8)
        if R is None or R.to_square == M.to_square: continue
        sib = [m for m in sib if not geometric(bd, M, m, R)]; rng.shuffle(sib); T = None
        if not sib: continue
        fw = without(bd, M, R, 8)
        if fw is None or fw - wM < .15: continue
        for m in sib[:5]:
            wT = ev(bd, m, 8)[0]
            if wT - wM >= .15: T = m; break
        if T is None: continue
        used = {M.from_square, M.to_square, R.from_square, R.to_square, T.to_square, b // 64, b % 64}
        path = chess.SquareSet.between(R.from_square, R.to_square); hot = {R.from_square, R.to_square}; a = bd.copy(stack=False); a.push(M); sup = a.attackers(False, R.to_square)
        free = [q for q in chess.SQUARES if bd.piece_at(q) is None and q not in used]; cand = []
        def put(x, q):
            if chess.square_distance(x, q) > 3: return None
            p = bd.piece_at(x)
            if p.piece_type == 1 and chess.square_rank(q) in (0, 7): return None
            e = bd.copy(stack=False); e.remove_piece_at(x); e.set_piece_at(q, p)
            if not e.is_valid() or e.is_check() != bd.is_check() or any(m not in e.legal_moves or e.gives_check(m) != bd.gives_check(m) or see(e, m) != see(bd, m) for m in (M, T)): return None
            return e
        for x in [q for q, p in bd.piece_map().items() if p.piece_type != 6 and q not in used]:
            own = bd.color_at(x)
            for q in free:
                pr = 3 * (q in path)
                if own and not pr:
                    e = bd.copy(stack=False); p = e.remove_piece_at(x); e.set_piece_at(q, p); pr = 2 * bool(set(e.attacks(q)) & hot) * (not set(bd.attacks(x)) & hot)
                elif not own and x in sup and not pr: pr = 1
                if pr: cand.append((pr + rng.random(), x, q))
        cand.sort(reverse=True); seen = {}; n = 0
        for _, x, q in cand:
            if n >= 10 or seen.get(x, 0) >= 3: continue
            er = put(x, q)
            if er is None: continue
            n += 1; seen[x] = seen.get(x, 0) + 1; w = ev(er, M, 8)[0]
            if w - wM < .15 or w > fw + .06 or abs(ev(er, T, 8)[0] - wT) >= .06: continue
            c = [z for z in free if z != q]; rng.shuffle(c); k = 0
            for z in c:
                if k >= 6: break
                ec = put(x, z)
                if ec is None: continue
                k += 1; w, r = ev(ec, M, 8)
                if abs(w - wM) >= .05 or r != R or abs(ev(ec, T, 8)[0] - wT) >= .06: continue
                # confirm deeper: the edit matters for M and not for T
                (o, r0), (r1, _r), (c1, rc) = (ev(e, M, 12) for e in (bd, er, ec)); to, tr, tc = (ev(e, T, 12)[0] for e in (bd, er, ec)); f = without(bd, M, R, 12)
                if r0 == R == rc and r1 - o >= .15 and f - o >= .12 and r1 <= f + .06 and abs(c1 - o) < .05 and to - o >= .12 and abs(tr - to) < .05 and abs(tc - to) < .05:
                    return [{"row": row, "class": "reply", "fen": fen, "rescue": er.fen(), "control": ec.fen(), "M": idx_of(M), "T": idx_of(T), "B": b, "R": idx_of(R), "how": "block" if q in path else ("guard" if bd.color_at(x) else "support"),
                             "wM": [round(v, 3) for v in (o, r1, c1, f)], "wT": [round(v, 3) for v in (to, tr, tc)], "wp": [round(o, 3)], "loss": round(ev(bd, mv_of(bd, b), 12)[0] - o, 3)}]
                break
    return []

class Capped:
    """Engine with a wall-clock cap, so a wedged search raises instead of hanging (normal searches here take milliseconds)."""
    def __init__(self, e): self.e = e
    def analyse(self, bd, lim, **k): return self.e.analyse(bd, chess.engine.Limit(depth=lim.depth, time=3), **k)

def start(): rd.init(); rd.W["e"] = Capped(rd.W["e"])
def stop():
    try: rd.W["e"].e.quit()
    except Exception: rd.W["e"].e.close()

def chunk(a):
    js, path = a; start(); n = bad = 0
    for j in js:
        try: r = work(j)
        except (chess.engine.EngineError, asyncio.TimeoutError, TimeoutError): bad += 1; stop(); start(); continue
        if not r: continue
        try: t = threat(r)
        except (chess.engine.EngineError, asyncio.TimeoutError, TimeoutError): bad += 1; continue
        for x, y in zip(r, t): x["threat"] = [y[0], round(y[1], 3)]; n += 1; open(path, "a").write(json.dumps(x) + "\n")
    stop(); return n, bad

if __name__ == "__main__":
    t0 = time.time(); val = Val(); S = splits(len(val)); a, n = int(sys.argv[2]), int(sys.argv[3])
    rows = np.random.default_rng(15).permutation(np.concatenate([S["test"], S["dev"][:5000]]))[a:a + n]
    torch.set_num_threads(4); hk = Hooked("weights/n9_full_ema"); pol, _ = hk.batched(*val.tensors(rows)); jobs = []
    for k, i in enumerate(rows):
        g = val.legal(i); b = val.best(i); jobs.append((int(i), board_of(val.boards[i], val.aux[i]).fen(), int(b), [int(g[j]) for j in torch.argsort(-pol[k, g]).tolist() if g[j] != b][:8]))
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(chunk, [(jobs[k::40], sys.argv[1]) for k in range(40)]))
    print(len(rows), "positions,", sum(r[0] for r in R), "cases,", sum(r[1] for r in R), "positions skipped (engine crash)", f"{time.time() - t0:.0f}s")
