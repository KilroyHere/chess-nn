"""Head-to-head match between two engines from book openings, each opening played with both colours.

    python -m pt.match data/models/keys180_final dm9m --book pt/openings_v2.epd --json out/m.json --pgn out/m.pgn

An engine is a checkpoint path (pt.model, policy argmax with the repetition filter, as in pt.play) or
`dm9m` (DeepMind's 9M action-value model, pt.dm9m). A path may end in `@la<k>` for the one-ply value
lookahead over the top k policy moves (pt.engine, hybrid weight 2), e.g. `data/models/keys180_final@la5`, or `@mcts<N>` for PUCT search with N evaluations per move (pt/mcts.py). Reports A's score and the Elo difference A - B with
a 95% interval from the per-game score variance (draws included).
"""

import argparse
import json
import math

import chess
import chess.pgn


def make_engine(name: str):
    if name == "dm9m":
        from pt.dm9m import DMEngine

        e = DMEngine()
        return e, e.n_params
    import torch

    from pt.engine import Engine
    from pt.model import load

    path, _, sims = name.partition("@mcts")
    path, _, la = path.partition("@la")
    m = load(path, "cuda" if torch.cuda.is_available() else "cpu")
    n = sum(p.numel() for p in m.parameters())
    if sims:
        from pt.mcts import MCTSEngine

        return MCTSEngine(m, sims=int(sims)), n
    return Engine(m, lookahead=int(la or 0)), n


def elo(s: float) -> float:
    s = min(max(s, 1e-4), 1 - 1e-4)
    return 400 * math.log10(s / (1 - s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--book", required=True)
    ap.add_argument("--json")
    ap.add_argument("--pgn")
    ap.add_argument("--max-plies", type=int, default=400)
    args = ap.parse_args()
    book = [" ".join(l.split(" ")[:6]) for l in open(args.book).read().split("\n") if l.strip()]
    (ea, na), (eb, nb) = make_engine(args.a), make_engine(args.b)
    print(f"A {args.a}: {na:,} params; B {args.b}: {nb:,} params; {2 * len(book)} games", flush=True)
    boards = [chess.Board(book[i // 2]) for i in range(2 * len(book))]
    a_white = [i % 2 == 0 for i in range(len(boards))]
    while True:
        live = [i for i, b in enumerate(boards) if not b.is_game_over(claim_draw=True) and len(b.move_stack) < args.max_plies]
        if not live:
            break
        for eng, is_a in ((ea, True), (eb, False)):
            # re-check: a game the first engine just finished must not be handed to the second
            turn = [i for i in live if not boards[i].is_game_over(claim_draw=True)
                    and ((boards[i].turn == chess.WHITE) == a_white[i]) == is_a]
            for i, mv in zip(turn, eng.best_moves([boards[i] for i in turn], 0.0, None, True)):
                boards[i].push(mv)
    pts, w, d, l = [], 0, 0, 0
    for b, aw in zip(boards, a_white):
        out = b.outcome(claim_draw=True)
        if out is None or out.winner is None:
            d += 1
            pts.append(0.5)
        elif out.winner == (chess.WHITE if aw else chess.BLACK):
            w += 1
            pts.append(1.0)
        else:
            l += 1
            pts.append(0.0)
    n = len(pts)
    s = sum(pts) / n
    se = math.sqrt(sum((p - s) ** 2 for p in pts) / (n - 1) / n)
    lo, hi = elo(s - 1.96 * se), elo(s + 1.96 * se)
    print(f"A +{w} ={d} -{l}  score {s:.3f}  Elo A-B {elo(s):+.0f} (95% CI {lo:+.0f} to {hi:+.0f})", flush=True)
    if args.json:
        json.dump({"a": args.a, "b": args.b, "params": [na, nb], "w": w, "d": d, "l": l, "score": s,
                   "elo_diff": round(elo(s)), "elo_ci": [round(lo), round(hi)], "book": args.book}, open(args.json, "w"))
    if args.pgn:
        with open(args.pgn, "w") as f:
            for b, aw in zip(boards, a_white):
                g = chess.pgn.Game.from_board(b)
                g.headers["White"], g.headers["Black"] = (args.a, args.b) if aw else (args.b, args.a)
                print(g, file=f, end="\n\n")


if __name__ == "__main__":
    main()
