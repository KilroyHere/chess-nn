"""Where does a model lose games? Play it against Stockfish, then review every model move with a
stronger Stockfish and classify the mistakes.

    python tools/diagnose.py data/models/keys180_final --level 2200 --games 100 --out out/diag_keys180

Writes <out>.pgn (all games) and <out>.json (per-move review) and prints a summary:
  - mistakes (win-chance drop >= 10 points) and blunders (>= 25) per game, by game phase
  - what the missed best move was (capture, check, promotion, quiet) and whether the model's move
    was a quiet move into a tactic
  - for draws and losses: the model's best win chance during the game (thrown wins)
Win chance uses the Lichess formula on centipawns, from the side to move.
"""

import argparse
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess
import chess.engine
import chess.pgn

from pt.engine import Engine
from pt.model import load
from pt.play import play_level


def win(cp):
    return 50 + 50 * (2 / (1 + math.exp(-0.00368208 * cp)) - 1)


def score_cp(s, turn):
    return s.pov(turn).score(mate_score=10000)


def phase(board):
    n = sum(len(board.pieces(t, c)) for t in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN) for c in (True, False))
    if board.ply() < 24:
        return "opening"
    return "endgame" if n <= 4 else "middlegame"


def review_game(args):
    board_moves, model_white, sf_path, depth = args
    sf = chess.engine.SimpleEngine.popen_uci(sf_path)
    sf.configure({"Threads": 1, "Hash": 32})
    b = chess.Board()
    out = []
    best_win = 0.0
    for mv in board_moves:
        mine = (b.turn == chess.WHITE) == model_white
        if mine:
            info = sf.analyse(b, chess.engine.Limit(depth=depth))
            best = info["pv"][0]
            before = win(score_cp(info["score"], b.turn))
            best_win = max(best_win, before)
            if mv == best:
                after = before
            else:
                b2 = b.copy()
                b2.push(mv)
                if b2.is_game_over():
                    res = b2.outcome()
                    after = 50.0 if res.winner is None else (100.0 if res.winner == b.turn else 0.0)
                else:
                    i2 = sf.analyse(b2, chess.engine.Limit(depth=depth))
                    after = win(score_cp(i2["score"], b.turn))
            out.append({
                "ply": b.ply(), "phase": phase(b), "fen": b.fen(), "move": mv.uci(), "best": best.uci(),
                "before": round(before, 1), "drop": round(max(0.0, before - after), 1),
                "best_capture": b.is_capture(best), "best_check": b.gives_check(best),
                "best_promo": best.promotion is not None, "move_capture": b.is_capture(mv),
                "legal": b.legal_moves.count(),
            })
        b.push(mv)
    sf.quit()
    return out, best_win


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--level", type=int, default=2200)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--depth", type=int, default=14)
    ap.add_argument("--stockfish", default="/opt/sf/stockfish")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch

    torch.set_num_threads(os.cpu_count())
    engine = Engine(load(args.checkpoint, "cpu"))
    w, d, l, s, draws, games = play_level(engine, args.level, args.games, 0.05, 8, 0.5, 0, True, args.stockfish)
    print(f"vs SF {args.level}: +{w} ={d} -{l} score {s:.3f} draws {dict(draws)}", flush=True)

    with open(args.out + ".pgn", "w") as f:
        for b, white in games:
            g = chess.pgn.Game.from_board(b)
            g.headers["White"], g.headers["Black"] = ("model", "sf") if white else ("sf", "model")
            print(g, file=f, end="\n\n")

    jobs = [(list(b.move_stack), white, args.stockfish, args.depth) for b, white in games]
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        reviews = list(pool.map(review_game, jobs))

    rows = []
    for gi, ((b, white), (moves, best_win)) in enumerate(zip(games, reviews)):
        res = b.outcome(claim_draw=True)
        r = "draw" if res is None or res.winner is None else ("win" if res.winner == (chess.WHITE if white else chess.BLACK) else "loss")
        rows.append({"game": gi, "result": r, "term": res.termination.name.lower() if res else "move_cap",
                     "plies": b.ply(), "best_win": round(best_win, 1), "moves": moves})
    with open(args.out + ".json", "w") as f:
        json.dump(rows, f)

    allm = [m for g in rows for m in g["moves"]]
    n = len(rows)
    print(f"\n{n} games, {len(allm)} model moves reviewed at depth {args.depth}")
    for name, lo in (("mistakes (>=10)", 10), ("blunders (>=25)", 25)):
        ms = [m for m in allm if m["drop"] >= lo]
        by = {p: sum(m["phase"] == p for m in ms) for p in ("opening", "middlegame", "endgame")}
        mv = {p: sum(m["phase"] == p for m in allm) for p in ("opening", "middlegame", "endgame")}
        print(f"{name}: {len(ms) / n:.2f} per game; by phase " + ", ".join(f"{p} {by[p]} ({100 * by[p] / max(mv[p], 1):.1f}% of {mv[p]} moves)" for p in by))
        kinds = {"best was capture": sum(m["best_capture"] for m in ms), "best was check": sum(m["best_check"] for m in ms),
                 "best was promotion": sum(m["best_promo"] for m in ms),
                 "best quiet": sum(not (m["best_capture"] or m["best_check"] or m["best_promo"]) for m in ms)}
        print("   " + ", ".join(f"{k} {v}" for k, v in kinds.items()))
    print("\nTotal win-chance lost by phase (sum of drops, per game):")
    for p in ("opening", "middlegame", "endgame"):
        print(f"   {p}: {sum(m['drop'] for m in allm if m['phase'] == p) / n:.1f}")
    for r in ("draw", "loss"):
        gs = [g for g in rows if g["result"] == r]
        thrown = [g for g in gs if g["best_win"] >= 75]
        terms = {}
        for g in gs:
            terms[g["term"]] = terms.get(g["term"], 0) + 1
        print(f"{r}s: {len(gs)}, of which had >=75% win chance at some point: {len(thrown)}; terminations {terms}")
    # where the decisive drop happened in thrown games
    for g in rows:
        if g["result"] != "win" and g["best_win"] >= 75:
            big = max(g["moves"], key=lambda m: m["drop"])
            print(f"   game {g['game']} {g['result']} ({g['term']}, {g['plies']} plies): peak {g['best_win']}%, worst move ply {big['ply']} "
                  f"{big['phase']} drop {big['drop']} played {big['move']} best {big['best']}")


if __name__ == "__main__":
    main()
