"""DAgger step 1: collect the positions the model itself reaches.

    python -m pt.dagger_gen out/final --out dagger/r1_fens.txt --positions 2000000 --stockfish /opt/sf/stockfish

Each worker (one CPU core, torch on CPU) plays batches of games: half self-play, half against
limited-strength Stockfish (match-like positions). Openings are sampled (2-12 plies at temperature 1),
then the model plays its top move with the repetition filter on, as in play.py, except that with
probability --explore a move is sampled at temperature 1, so the data also covers how to recover from
its own mistakes. Every position where the model is to move is kept, deduplicated on board + side +
castling + en passant, with puzzle positions (and their solution lines) excluded.
"""

import argparse
import os
import random
import time
from multiprocessing import Pool

import chess
import chess.engine
import numpy as np

from pawn.board import fen_key

LEVELS = (1600, 1900, 2200, 2500)
MAX_PLY = 300
W = {}


def init_worker(ckpt, sf_path, exclude, explore, movetime):
    import torch

    torch.set_num_threads(1)
    from pt.engine import Engine
    from pt.model import load

    W.update(engine=Engine(load(ckpt, "cpu"), batch=256), exclude=exclude, explore=explore, movetime=movetime, sf=None)
    if sf_path:
        W["sf"] = chess.engine.SimpleEngine.popen_uci(sf_path)
        W["sf"].configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True})


def play_batch(task):
    """(seed, games, level or None) -> {fen_key: fen} of model-to-move positions."""
    seed, n, level = task
    rng = np.random.default_rng(seed)
    eng, sf = W["engine"], W["sf"]
    if level is not None:
        sf.configure({"UCI_Elo": level})
    limit = chess.engine.Limit(time=W["movetime"])
    boards = [chess.Board() for _ in range(n)]
    open_plies = rng.integers(2, 13, n)
    model_white = rng.random(n) < 0.5
    out = {}
    while True:
        live = [i for i, b in enumerate(boards) if b.ply() < MAX_PLY and not b.is_game_over(claim_draw=True)]
        if not live:
            break
        if level is None:
            mine, theirs = live, []
        else:
            mine = [i for i in live if (boards[i].turn == chess.WHITE) == model_white[i]]
            theirs = [i for i in live if (boards[i].turn == chess.WHITE) != model_white[i]]
        for i in mine:
            if boards[i].ply() >= open_plies[i]:
                fen = boards[i].fen()
                k = fen_key(fen)
                if k not in W["exclude"]:
                    out[k] = fen
        explore = [i for i in mine if boards[i].ply() < open_plies[i] or rng.random() < W["explore"]]
        ex = set(explore)
        greedy = [i for i in mine if i not in ex]
        for group, t in ((explore, 1.0), (greedy, 0.0)):
            if group:
                for i, mv in zip(group, eng.best_moves([boards[i] for i in group], t, rng, avoid_repetition=True)):
                    boards[i].push(mv)
        for i in theirs:
            boards[i].push(sf.play(boards[i], limit).move)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--positions", type=int, default=2_000_000)
    ap.add_argument("--games-per-task", type=int, default=64)
    ap.add_argument("--explore", type=float, default=0.1)
    ap.add_argument("--movetime", type=float, default=0.02, help="Stockfish seconds per move (opponent)")
    ap.add_argument("--stockfish", default="stockfish")
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from prep import puzzle_keys

    exclude = puzzle_keys(args.puzzles)
    # Even task ids are self-play, odd ones play Stockfish at a rotating level.
    # Pool.imap drains its input eagerly, so tasks go out in finite waves of 2 per worker.
    task = lambda t: (args.seed * 10**7 + t, args.games_per_task, None if t % 2 == 0 else LEVELS[(t // 2) % len(LEVELS)])
    seen, t0, games, nxt = {}, time.time(), 0, 0
    with Pool(args.workers, initializer=init_worker, initargs=(args.checkpoint, args.stockfish, exclude, args.explore, args.movetime)) as pool:
        while len(seen) < args.positions:
            wave = [task(t) for t in range(nxt, nxt + 2 * args.workers)]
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
