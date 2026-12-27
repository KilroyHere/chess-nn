"""A14 follow-up (added after the main result): only replies that are harmless until M is played, and M's logit by itself. (CPU, ~1 min)

    PYTHONPATH=. python tools/reply_strict.py weights/n9_full_ema experiments/interp/reply_strict_n9 [threads]

strict = reply class, side to move not in check, and R is illegal if M is skipped (null move) or, played then, leaves us within 0.05 win probability of B's value
(Stockfish 16 depth 12). M's logit is taken against the mean of the other legal moves, B left out.
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import chess, chess.engine, numpy as np, torch
from pawn.board import cp_to_wp, encode_fen
from tools.hooked import Hooked
from tools.sacrifice_data import mv_of

def threat(ds):
    e = chess.engine.SimpleEngine.popen_uci("/usr/games/stockfish"); e.configure({"Threads": 1, "Hash": 16}); out = []
    try:
        for d in ds:
            bd = chess.Board(d["fen"])
            if bd.is_check(): out.append(("in check", 9.)); continue
            f = d["fen"].split(); f[1], f[3] = "b", "-"; n = chess.Board(" ".join(f)); R = chess.Move(d["R"] // 64, d["R"] % 64)
            if n.piece_type_at(R.from_square) == 1 and R.to_square < 8: R.promotion = 5
            if not n.is_valid() or R not in n.legal_moves: out.append(("illegal before M", 0.)); continue
            n.push(R); 
            if n.is_game_over(): out.append(("legal", d["wp"][0] + d["loss"] if n.is_checkmate() else 0.)); continue
            s = e.analyse(n, chess.engine.Limit(depth=12))["score"].pov(True); w = float(s.mate() > 0) if s.is_mate() else cp_to_wp(s.score()); out.append(("legal", d["wp"][0] + d["loss"] - w))
    finally: e.quit()
    return out

if __name__ == "__main__":
    torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 4); src, out = sys.argv[1:3]
    D = [d for d in map(json.loads, open("experiments/interp/reply_edits.jsonl")) if d["class"] == "reply"]
    with ProcessPoolExecutor(4) as ex: parts = list(ex.map(threat, [D[k::4] for k in range(4)]))
    th = [None] * len(D)
    for k in range(4): th[k::4] = parts[k]
    S = [d for d, t in zip(D, th) if t[0] != "in check" and t[1] < .05]; ill = np.array([t[0].startswith("ill") for t in th if t[0] != "in check" and t[1] < .05]); N = len(S)
    hk = Hooked(src); L = hk.L; rng = np.random.default_rng(0); ar = torch.arange(N)
    def enc(k):
        e = [encode_fen(d[k]) for d in S]; return torch.tensor(np.stack([x[0] for x in e]).astype(np.int64)), torch.tensor([[int(x[1]), int(x[2])] for x in e])
    def leg(k):
        m = torch.zeros(N, 4096, dtype=torch.bool)
        for i, d in enumerate(S):
            for x in chess.Board(d[k]).legal_moves: m[i, x.from_square * 64 + x.to_square] = True
            m[i, d["M"]] = m[i, d["B"]] = False
        return m
    M, B, R = (torch.tensor([d[k] for d in S]) for k in "MBR"); BD = {k: enc(k) for k in ("fen", "rescue", "control")}; LG = leg("fen") & leg("rescue") & leg("control")
    def sc(p, s=slice(None)):  # M and B against the other moves legal on all three boards
        o = (p * LG[s]).sum(1) / LG[s].sum(1).clamp_min(1); q = ar[:len(p)]; return p[q, M[s]] - o, p[q, B[s]] - o
    V, res0 = {}, None
    with torch.no_grad():
        for k, (b, a) in BD.items():
            o = [hk.run(b[i:i+100], a[i:i+100], keep=("resid",) if k == "fen" else ()) for i in range(0, N, 100)]; V[k] = [x.numpy() for x in sc(torch.cat([x.pol for x in o]))]
            if k == "fen": res0 = [torch.cat([x.resid[(l, "post")] for x in o]) for l in range(L)]
    ok = (LG.sum(1) > 0).numpy(); 
    def ci(v, f=np.mean):
        v = np.asarray(v, float); return [round(float(f(v)), 3), *np.percentile([f(v[rng.integers(0, len(v), len(v))]) for _ in range(1000)], [2.5, 97.5]).round(3).tolist()]
    dM, dB = (V["rescue"][j] - V["control"][j] for j in (0, 1)); res = {"model": src, "strict cases": N, "of which R illegal before M": int(ill.sum()), "true gain (win prob)": round(float(np.mean([d["d_rescue"] - d["d_control"] for d in S])), 3),
        "M's logit, rescue - control": ci(dM[ok]), "share rising": ci(dM[ok] > 0), "B's logit, rescue - control": ci(dB[ok]), "M's logit, R illegal before M": ci(dM[ok & ill]), "share rising, R illegal before M": ci(dM[ok & ill] > 0)}
    b, a = BD["rescue"]; full = V["rescue"][0] - V["fen"][0]; G = {"R from": R // 64, "R to": R % 64}
    c = []
    for i, d in enumerate(S):
        used = {d["x"], d["xr"], d["xc"], *(q for k in "MBR" for q in (d[k] // 64, d[k] % 64))}; bo = BD["fen"][0][i]; sd = lambda s: (int(bo[s]) > 0) + (int(bo[s]) > 6); r = []
        for q in (d["R"] // 64, d["R"] % 64):
            z = [s for s in range(64) if s not in used and s not in r]; y = [s for s in z if sd(s) == sd(q)]; r.append(int(rng.choice([s for s in y if bo[s] == bo[q]] or y or z)))
        c.append(r)
    G["R from + to"] = torch.stack([R // 64, R % 64], 1); G["matched bystanders"] = torch.tensor(c); G["M to"] = M % 64; res["share of M's rise undone by the original residual"] = {}; fr = lambda v: v[:, 0].sum() / v[:, 1].sum()
    with torch.no_grad():
        for l in [x - 1 for x in (3, 5, 7, 9, 11)]:
            row = {}
            for k, sq in G.items():
                mk = torch.zeros(N, 64, dtype=torch.bool).scatter_(1, sq.view(N, -1), True); z = []
                for i in range(0, N, 100):
                    s = slice(i, i+100); z.append(sc(hk.run(b[s], a[s], resid_patch={(l, "post"): lambda x, s=s: torch.where(mk[s][..., None], res0[l][s], x)}).pol, s)[0])
                row[k] = ci(np.c_[V["rescue"][0] - torch.cat(z).numpy(), full][ok], fr)
            res["share of M's rise undone by the original residual"][f"after layer {l+1}"] = row
    json.dump(res, open(out + ".json", "w"), indent=1); [print(k, v) if not isinstance(v, dict) else [print(k2, v2) for k2, v2 in v.items()] for k, v in res.items()]
