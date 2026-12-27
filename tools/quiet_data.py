"""A18: cases where the refutation is quiet (no capture, no check), and some forcing ones to compare. Stockfish 16, 4 processes, ~10 min for all rows.

    PYTHONPATH=. python tools/quiet_data.py experiments/interp/quiet_edits.jsonl [first] [count]
"""
import asyncio, json, sys, time
from concurrent.futures import ProcessPoolExecutor
import chess, chess.engine, numpy as np, torch
import tools.reply_data as rd
from tools.hooked import Hooked, Val, board_of, splits
from tools.reply_data import ev
from tools.reply_strict import threat
from tools.sacrifice_data import mv_of, see

class Capped:
    """engine with a wall-clock cap, so a wedged search raises instead of hanging"""
    def __init__(s, e): s.e = e
    def analyse(s, b, lim, **k): return s.e.analyse(b, chess.engine.Limit(depth=lim.depth, time=3), **k)
    def play(s, b, lim, **k): return s.e.play(b, chess.engine.Limit(depth=lim.depth, time=3), **k)
def start(): rd.init(); rd.W["e"] = Capped(rd.W["e"])
def stop():
    try: rd.W["e"].e.quit()
    except Exception: rd.W["e"].e.close()

def follow(fen, M, R):
    """what R threatens: value for us after R if we may move / if we pass, and the opponent's best follow-up when we pass"""
    b = chess.Board(fen); b.push(mv_of(b, M)); r = chess.Move(R // 64, R % 64)
    if b.piece_type_at(r.from_square) == 1 and r.to_square < 8: r.promotion = 5
    b.push(r); e = rd.W["e"]; wp = lambda s: float(s.mate() > 0) if s.is_mate() else rd.cp_to_wp(s.score()); w = wp(e.analyse(b, chess.engine.Limit(depth=12))["score"].pov(True))
    if b.is_check(): return {"w_after_R": round(w, 3), "F": None}
    f = b.fen().split(); f[1], f[3] = "b", "-"; n = chess.Board(" ".join(f))
    if not n.is_valid(): return {"w_after_R": round(w, 3), "F": None}
    i = e.analyse(n, chess.engine.Limit(depth=12)); m = i["pv"][0]; p = n.piece_at(m.to_square)
    return {"w_after_R": round(w, 3), "w_if_pass": round(wp(i["score"].pov(True)), 3), "F": m.from_square * 64 + m.to_square, "F_takes": p.piece_type if p else 0, "F_same_piece": m.from_square == r.to_square, "F_check": n.gives_check(m), "F_mate": i["score"].pov(False).is_mate() and i["score"].pov(False).mate() > 0}

def one(job):
    row, fen, b, tops, want = job; bd = chess.Board(fen)
    for t in tops:
        M = mv_of(bd, t)
        if see(bd, M) < 0: continue
        w, R = ev(bd, M, 8)
        if R is None or R.to_square == M.to_square: continue
        a = bd.copy(stack=False); a.push(M); quiet = not a.is_capture(R) and not a.gives_check(R) and R.promotion is None
        if quiet != (want == "quiet"): continue
        r = rd.work((row, fen, b, [t]))
        if r and r[0]["class"] == "reply":
            a = bd.copy(stack=False); a.push(M); R2 = chess.Move(r[0]["R"] // 64, r[0]["R"] % 64); q = not a.is_capture(R2) and not a.gives_check(R2) and not (a.piece_type_at(R2.from_square) == 1 and R2.to_square < 8)
            if q == (want == "quiet"): return {**r[0], "kind": want, **follow(fen, r[0]["M"], r[0]["R"])}

def chunk(a):
    js, path = a; start(); n = bad = 0
    for split, *j in js:
        try:
            r = one(j)
            if r: t = threat([r])[0]; r["threat"] = [t[0], round(t[1], 3)]; r["split"] = split; open(path, "a").write(json.dumps(r) + "\n"); n += 1
        except (chess.engine.EngineError, asyncio.TimeoutError, TimeoutError): bad += 1; stop(); start()
    stop(); return n, bad

if __name__ == "__main__":
    t0 = time.time(); val = Val(); S = splits(len(val)); a, n = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 30000)
    rows = np.random.default_rng(18).permutation(np.concatenate([S["dev"], S["test"]]))[a:a + n]; te = set(S["test"].tolist()); torch.set_num_threads(4); hk = Hooked("weights/n9_full_ema"); pol, _ = hk.batched(*val.tensors(rows)); jobs = []
    for k, i in enumerate(rows):
        g = val.legal(i); b = val.best(i); jobs.append(("test" if int(i) in te else "find", int(i), board_of(val.boards[i], val.aux[i]).fen(), int(b), [int(g[j]) for j in torch.argsort(-pol[k, g]).tolist() if g[j] != b][:8], "forcing" if k % 4 == 0 else "quiet"))
    del pol; print("network pass done", f"{time.time()-t0:.0f}s", flush=True); c = 80
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(chunk, [(jobs[k::c], sys.argv[1]) for k in range(c)]))
    print(len(rows), "positions,", sum(r[0] for r in R), "cases,", sum(r[1] for r in R), "skipped after an engine crash", f"{time.time() - t0:.0f}s")
