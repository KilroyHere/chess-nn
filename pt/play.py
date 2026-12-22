"""Play Pawn (policy only, no search) against Stockfish at fixed UCI_Elo levels.

    python -m pt.play out/best_ema --levels 1600 1900 2200 --games 200 --avoid-repetition

PyTorch port of play.py. The Stockfish worker pool is sized to the CPU count so Stockfish never
gets less CPU than its 50 ms per move (oversubscription would weaken it and inflate the Elo).
"""

import argparse
import json
import math
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine
import numpy as np

from pt.engine import Engine
from pt.model import load


def play_level(engine, level, games, movetime, open_plies, temp, seed, avoid_repetition, sf_path="stockfish", book=None):
    """book: list of start FENs; each is played twice, once with each colour (games = 2 * len(book))."""
    rng = np.random.default_rng(seed)
    if book:
        games = 2 * len(book)
    sfs = [chess.engine.SimpleEngine.popen_uci(sf_path) for _ in range(games)]
    for sf in sfs:
        sf.configure({"UCI_LimitStrength": True, "UCI_Elo": level, "Threads": 1, "Hash": 16})
    boards = [chess.Board(book[i // 2]) if book else chess.Board() for i in range(games)]
    model_white = [i % 2 == 0 for i in range(games)]
    limit = chess.engine.Limit(time=movetime)
    with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool:  # the CPUs this process may use (taskset)
        while True:
            live = [i for i, b in enumerate(boards) if not b.is_game_over(claim_draw=True) and len(b.move_stack) < 400]
            if not live:
                break
            mine = [i for i in live if (boards[i].turn == chess.WHITE) == model_white[i]]
            theirs = [i for i in live if i not in set(mine)]
            opening = [i for i in mine if len(boards[i].move_stack) < open_plies]
            rest = [i for i in mine if len(boards[i].move_stack) >= open_plies]
            for group, t in ((opening, temp), (rest, 0.0)):
                picks = engine.best_moves([boards[i] for i in group], t, rng, avoid_repetition)
                for i, mv in zip(group, picks):
                    boards[i].push(mv)
            for i, res in zip(theirs, pool.map(lambda i: sfs[i].play(boards[i], limit), theirs)):
                boards[i].push(res.move)
    for sf in sfs:
        sf.quit()
    w = d = l = 0
    draws = Counter()
    for b, white in zip(boards, model_white):
        out = b.outcome(claim_draw=True)
        if out is None or out.winner is None:
            d += 1
            draws[out.termination.name.lower() if out else "move_cap"] += 1
        elif out.winner == (chess.WHITE if white else chess.BLACK):
            w += 1
        else:
            l += 1
    score = (w + 0.5 * d) / games
    return w, d, l, score, draws, list(zip(boards, model_white))


def _ll(results, r):
    ll = 0.0
    for opp, s, n in results:
        p = 1 / (1 + 10 ** ((opp - r) / 400))
        ll += n * (s * math.log(p) + (1 - s) * math.log(1 - p))
    return ll


def mle_elo(results, ci=False):
    """Maximum-likelihood rating given (opponent_elo, score, games) triples. ci=True also returns a 95%
    interval from the likelihood profile (log-likelihood within 1.92 of the maximum). Treating each game
    as a Bernoulli trial on its score overstates the variance when there are draws, so the interval is
    slightly conservative."""
    lls = {r: _ll(results, r) for r in range(600, 3400)}
    best = max(lls, key=lls.get)
    if not ci:
        return best
    inside = [r for r, v in lls.items() if v >= lls[best] - 1.92]
    return best, min(inside), max(inside)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--levels", type=int, nargs="+", default=[1320, 1600, 1900, 2200])
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--movetime", type=float, default=0.05)
    ap.add_argument("--open-plies", type=int, default=8, help="plies sampled with temperature for variety")
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--avoid-repetition", action="store_true")
    ap.add_argument("--use-q", action="store_true", help="pick moves with the action-value head")
    ap.add_argument("--iters", type=int, help="core repeats for a recurrent model (default: its own)")
    ap.add_argument("--steps", type=int, help="denoising passes for a diffuse model (default: its own)")
    ap.add_argument("--use-line", action="store_true", help="diffuse model: play the main line's first move token")
    ap.add_argument("--no-commit-first", action="store_true", help="diffuse model: never unmask the PVs' first moves")
    ap.add_argument("--stockfish", default="stockfish")
    ap.add_argument("--json", help="write results here")
    ap.add_argument("--book", help="EPD/FEN file of start positions, each played with both colours (protocol v2)")
    ap.add_argument("--pgn", help="write all games here")
    ap.add_argument("--lookahead", type=int, default=0,
                    help="one-ply value lookahead over the top k policy moves (0 = off, 999 = all legal moves)")
    ap.add_argument("--la-weight", type=float, default=2.0)
    ap.add_argument("--mcts", type=int, default=0, help="PUCT search with this many network evaluations per move (pt/mcts.py)")
    ap.add_argument("--cpuct", type=float, default=2.0)
    ap.add_argument("--fpu", type=float, default=0.3)
    ap.add_argument("--policy-temp", type=float, default=1.0)
    args = ap.parse_args()
    book = [l.split(" ")[0:6] for l in open(args.book).read().split("\n") if l.strip()] if args.book else None
    book = [" ".join(f) for f in book] if book else None

    import torch

    if args.checkpoint == "dm9m":  # DeepMind's 9M action-value model (pt/dm9m.py)
        from pt.dm9m import DMEngine

        engine = DMEngine()
    elif args.mcts:
        from pt.mcts import MCTSEngine

        engine = MCTSEngine(load(args.checkpoint, "cuda" if torch.cuda.is_available() else "cpu"), sims=args.mcts,
                            c_puct=args.cpuct, fpu=args.fpu, policy_temp=args.policy_temp)
    else:
        engine = Engine(load(args.checkpoint, "cuda" if torch.cuda.is_available() else "cpu"), use_q=args.use_q,
                        iters=args.iters, lookahead=args.lookahead, la_weight=args.la_weight, steps=args.steps,
                        use_line=args.use_line, commit_first=not args.no_commit_first)
    rows = []
    results = []
    for k, level in enumerate(args.levels):
        w, d, l, s, draws, played = play_level(
            engine, level, args.games, args.movetime, 0 if book else args.open_plies, args.temp, k, args.avoid_repetition,
            args.stockfish, book
        )
        if args.pgn:
            import chess.pgn

            with open(args.pgn, "a") as f:
                for b, white in played:
                    g = chess.pgn.Game.from_board(b)
                    g.headers["White"], g.headers["Black"] = ("model", f"sf{level}") if white else (f"sf{level}", "model")
                    print(g, file=f, end="\n\n")
        rows.append({"level": level, "w": w, "d": d, "l": l, "score": s, "draws": dict(draws)})
        perf = level + 400 * math.log10(max(s, 1e-3) / max(1 - s, 1e-3))
        print(f"vs SF {level}: +{w} ={d} -{l}  score {s:.3f}  perf {perf:.0f}  draws {dict(draws)}", flush=True)
        results.append((level, s, w + d + l))
    elo, lo, hi = mle_elo(results, ci=True)
    print(f"estimated Elo (Stockfish UCI_Elo scale): {elo} (95% CI {lo}-{hi})")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"checkpoint": args.checkpoint, "use_q": args.use_q, "lookahead": args.lookahead, "la_weight": args.la_weight,
                       "mcts": args.mcts and {"sims": args.mcts, "cpuct": args.cpuct, "fpu": args.fpu, "policy_temp": args.policy_temp}, "iters": args.iters,
                       "steps": args.steps, "use_line": args.use_line,
                       "commit_first": not args.no_commit_first, "levels": rows, "elo": elo,
                       "elo_ci": [lo, hi], "book": args.book, "movetime": args.movetime}, f)


if __name__ == "__main__":
    main()
