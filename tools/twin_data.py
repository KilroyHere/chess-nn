"""Twin moves for A15: other moves in A14's reply cases that the reply does not refute. Stockfish 16, 4 processes, ~1 min.

    PYTHONPATH=. python tools/twin_data.py experiments/interp/reply_twins.jsonl
"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
import chess, numpy as np
import tools.reply_data as rd
from tools.reply_strict import threat
from tools.sacrifice_data import mv_of, see

def geometric(bd, M, T, R):
    a, b = bd.copy(stack=False), bd.copy(stack=False); a.push(M); b.push(T)
    if R not in b.legal_moves: return True
    return T.to_square == R.from_square or b.is_check() or len(b.attackers(True, R.to_square)) > len(a.attackers(True, R.to_square))

def work(d):
    bd, er, ec = (chess.Board(d[k]) for k in ("fen", "rescue", "control")); M, B = mv_of(bd, d["M"]), mv_of(bd, d["B"]); rng = np.random.default_rng(d["row"])
    R = chess.Move(d["R"] // 64, d["R"] % 64); a = bd.copy(stack=False); a.push(M)
    if a.piece_type_at(R.from_square) == 1 and R.to_square < 8: R.promotion = 5
    wM = rd.ev(bd, M, 10)[0]; out = {"same": [], "other": []}
    L = [m for m in bd.legal_moves if m not in (M, B) and m.promotion in (None, 5) and m in er.legal_moves and m in ec.legal_moves and see(bd, m) >= 0 and see(er, m) == see(bd, m) == see(ec, m)]
    if d["B"] // 64 == d["M"] // 64: L.append(B)  # the best move may itself be a same-piece twin
    for k, cap in (("same", 12), ("other", 5)):
        c = [m for m in L if (m.from_square == M.from_square) == (k == "same")]; rng.shuffle(c); n = 0
        for m in c[:12]:
            if n >= cap or (k == "other" and n >= 2): break
            w = rd.ev(bd, m, 10)[0]
            if w - wM < .12 or abs(rd.ev(er, m, 10)[0] - w) >= .05 or abs(rd.ev(ec, m, 10)[0] - w) >= .05: continue
            n += 1; out[k].append({"m": m.from_square * 64 + m.to_square, "geometric": bool(geometric(bd, M, m, R)), "gain": round(w - wM, 3)})
    return {"row": d["row"], **out}

def chunk(ds):
    rd.init()
    try: r = [work(d) for d in ds]
    finally: rd.W["e"].quit()
    for x, t in zip(r, threat(ds)): x["threat"] = [t[0], round(t[1], 3)]
    return r

if __name__ == "__main__":
    t0 = time.time(); D = [d for d in map(json.loads, open("experiments/interp/reply_edits.jsonl")) if d["class"] == "reply"]; T = [None] * len(D)
    with ProcessPoolExecutor(4) as ex:
        for k, r in enumerate(ex.map(chunk, [D[k::16] for k in range(16)])): T[k::16] = r
    open(sys.argv[1], "w").write("".join(json.dumps(x) + "\n" for x in T)); s = [t for x in T for t in x["same"]]
    print(f"{time.time()-t0:.0f}s cases {len(T)}, with same-piece twin {sum(bool(x['same']) for x in T)}, other-piece {sum(bool(x['other']) for x in T)}; same-piece twins {len(s)}, deeper {sum(not t['geometric'] for t in s)} in {sum(any(not t['geometric'] for t in x['same']) for x in T)} cases")
