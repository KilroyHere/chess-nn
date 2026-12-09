import json, sys, chess, numpy as np, torch
sys.path.insert(0, "work/pawn")
from pt.model import load
from pawn.board import encode_fen
rng = np.random.default_rng(1); fens = []
while len(fens) < 40:
    b = chess.Board()
    for _ in range(int(rng.integers(0, 90))):
        ms = list(b.legal_moves)
        if not ms: break
        b.push(ms[int(rng.integers(len(ms)))])
    if not b.is_game_over(): fens.append(b.fen())
out = {}
for name, path in [("phase4", "res/p4m/out/final"), ("released", "work/pawn/weights/pawn-1m")]:
    m = load(path); e = [encode_fen(f) for f in fens]
    with torch.no_grad():
        p, v = m(torch.tensor(np.stack([x[0] for x in e])).long(), torch.tensor([[x[1], x[2]] for x in e]).long())
    out[name] = {"pol": p.numpy().tolist(), "val": torch.sigmoid(v).numpy().tolist()}
json.dump({"fens": fens, **out}, open("play/ref.json", "w"))
