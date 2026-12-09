"""Comparison arm for DAgger: collect positions from Stockfish self-play instead of the model's games.

    python -m pt.sf_selfplay --out dagger/sf_fens.txt --positions 2000000 --stockfish /opt/sf/stockfish

Mirrors pt/dagger_gen.py so that only the player differs: openings are sampled for 2-12 plies, after
which Stockfish (full strength, --nodes per move) plays its best move, except that with probability
--explore it picks uniformly among its top 5. "Sampled" here means a softmax over Stockfish's top-5
evaluations with a 1-pawn temperature, so openings stay sound. Games end at game over (draws claimed),
300 plies, or once one side is ahead by more than --adjudicate centipawns. Every position past the
opening is kept, deduplicated on board + side + castling + en passant, with puzzle positions excluded.
Label the output with pt/dagger_label.py exactly like the DAgger positions.
"""

import argparse
import math
import os
import random
import time
from multiprocessing import Pool

import chess
import chess.engine
import numpy as np

from pawn.board import fen_key

MAX_PLY = 300
W = {}


def init_worker(sf_path, exclude, explore, nodes, adjudicate):
    W.update(exclude=exclude, explore=explore, limit=chess.engine.Limit(nodes=nodes), adjudicate=adjudicate)
    W["sf"] = chess.engine.SimpleEngine.popen_uci(sf_path)
    W["sf"].configure({"Threads": 1, "Hash": 16})


def cp(info, turn):
    s = info["score"].pov(turn)
    return s.score(mate_score=10_000)


def play_batch(task):
    """(seed, games) -> {fen_key: fen} of positions from Stockfish self-play."""
    seed, n = task
    rng = np.random.default_rng(seed)
    sf, limit, out = W["sf"], W["limit"], {}
    for _ in range(n):
        b = chess.Board()
        open_plies = int(rng.integers(2, 13))
        while b.ply() < MAX_PLY and not b.is_game_over(claim_draw=True):
            if b.ply() >= open_plies:
                fen = b.fen()
                k = fen_key(fen)
                if k not in W["exclude"]:
                    out[k] = fen
            if b.ply() < open_plies or rng.random() < W["explore"]:
                infos = [i for i in sf.analyse(b, limit, multipv=5) if i.get("pv")]
                if b.ply() < open_plies:
                    s = np.array([cp(i, b.turn) for i in infos], dtype=float) / 100.0
                    p = np.exp(s - s.max())
                    mv = infos[int(rng.choice(len(infos), p=p / p.sum()))]["pv"][0]
                else:
                    mv = infos[int(rng.integers(len(infos)))]["pv"][0]
                b.push(mv)
            else:
                info = sf.analyse(b, limit)
                if abs(cp(info, b.turn)) > W["adjudicate"]:
                    break
                b.push(info["pv"][0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--positions", type=int, default=2_000_000)
    ap.add_argument("--games-per-task", type=int, default=8)
    ap.add_argument("--explore", type=float, default=0.1)
    ap.add_argument("--nodes", type=int, default=20_000, help="Stockfish nodes per self-play move")
    ap.add_argument("--adjudicate", type=int, default=1000, help="stop a game once |eval| exceeds this (cp)")
    ap.add_argument("--stockfish", default="stockfish")
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from prep import puzzle_keys

    exclude = puzzle_keys(args.puzzles)
    seen, t0, games, nxt = {}, time.time(), 0, 0
    with Pool(args.workers, initializer=init_worker, initargs=(args.stockfish, exclude, args.explore, args.nodes, args.adjudicate)) as pool:
        while len(seen) < args.positions:
            wave = [(args.seed * 10**7 + t, args.games_per_task) for t in range(nxt, nxt + 2 * args.workers)]
            nxt += len(wave)
            for res in pool.imap_unordered(play_batch, wave):
                seen.update(res)
                games += args.games_per_task
            print(f"{games} games, {len(seen):,} positions, {time.time() - t0:.0f}s", flush=True)
    fens = list(seen.values())
    random.Random(args.seed).shuffle(fens)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".tmp", "w") as f:
        f.write("\n".join(fens[: args.positions]) + "\n")
    os.replace(args.out + ".tmp", args.out)
    print(f"wrote {min(len(fens), args.positions):,} positions from {games} games to {args.out}", flush=True)


if __name__ == "__main__":
    main()
