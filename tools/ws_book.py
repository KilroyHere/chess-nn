"""Openings for head-to-head games: 2,000 balanced early positions from the fit file's last 100,000 rows (never fitted on)."""
import chess
import numpy as np

from tools.hooked import to_fen

d = np.load("data/ws/fit.npz")
n = len(d["value"])
b, a, v = (d[k][n - 100000:] for k in ("boards", "aux", "value"))
book_v2 = {" ".join(l.split()[:1]) for l in open("pt/openings_v2.epd")}
men, home = (b > 0).sum(1), np.isin(b[:, :8], [2, 3, 4, 5]).sum(1) + np.isin(b[:, 56:], [8, 9, 10, 11]).sum(1)
ok = np.flatnonzero((men >= 26) & (men < 32) & (home >= 5) & (np.abs(v - 0.5) <= 0.05))
out = []
for i in np.random.default_rng(2027).permutation(ok):
    fen = to_fen(b[i], a[i])
    bd = chess.Board(fen)
    if fen.split()[0] in book_v2 or not bd.is_valid() or bd.is_check():
        continue
    out.append(bd.fen())
    if len(out) == 2000:
        break
open("experiments/weightspace/openings_ws.epd", "w").write("\n".join(out) + "\n")
print(len(ok), len(out), out[:4])
