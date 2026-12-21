"""Stream the Lichess evaluation dump from stdin and write training shards.

Adapted from Pawn by Deven Joshi (https://github.com/d3xvn/pawn, MIT).

    curl -s https://database.lichess.org/lichess_db_eval.jsonl.zst \
      | zstd -dc | python prep.py --max 180000000

Per position we store the board, every legal move (up to K_LEGAL from/to slots, Stockfish's
multi-PV moves first), a soft policy target over those moves (non-zero only for the multi-PV moves),
per-move win probabilities where known (NaN otherwise), the side-to-move win probability, and the
first LINE_LEN moves of each multi-PV line (root frame, -1 padded).
This is the same shard format pt/prep_chessbench.py writes, so one trainer reads both.
"""

import argparse
import itertools
import json
import math
import os
import sys
from multiprocessing import Pool

import chess
import numpy as np

from pawn.board import encode_fen, fen_key, pv_wp_white, uci_to_idx

K = 5
K_LEGAL = 64  # legal-move slots per position (max seen in 30K Lichess positions: 62)
PAD = 65535
CASTLE_KING_TAKES_ROOK = {"e1h1": "e1g1", "e1a1": "e1c1", "e8h8": "e8g8", "e8a8": "e8c8"}
POLICY_TAU = 0.02  # win-probability gap that costs a factor of e in target mass
LINE_LEN = 4  # moves kept from each multi-PV line (move 1 = that PV's first move), in the root frame
EXCLUDE: set = set()


def puzzle_keys(path: str) -> set:
    import csv

    keys = set()
    with open(path) as f:
        for row in csv.DictReader(f):
            board = chess.Board(row["FEN"])
            keys.add(fen_key(board.fen()))
            for mv in row["Moves"].split():
                board.push_uci(mv)
                keys.add(fen_key(board.fen()))
    return keys


def init_worker(keys):
    global EXCLUDE
    EXCLUDE = keys


def line_indices(fen, line, flip):
    """The first LINE_LEN moves of a PV as root-frame from/to indices; stops at the first illegal move."""
    board, out = chess.Board(fen), []
    for uci in line.split()[:LINE_LEN]:
        try:
            mv = board.parse_uci(uci)  # also turns king-takes-rook castling into the standard form
        except ValueError:
            break
        out.append(uci_to_idx(mv.uci(), flip))
        board.push(mv)
    return out


def parse(lines):
    n = len(lines)
    boards = np.zeros((n, 64), np.uint8)
    aux = np.zeros((n, 2), np.uint8)
    moves_a = np.full((n, K_LEGAL), PAD, np.uint16)
    probs = np.zeros((n, K_LEGAL), np.float16)
    q = np.full((n, K_LEGAL), np.nan, np.float16)
    value = np.zeros(n, np.float16)
    pvl = np.full((n, K, LINE_LEN), -1, np.int16)  # -1 = no move
    j = 0
    for line in lines:
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        fen = d["fen"]
        if fen_key(fen) in EXCLUDE or not d["evals"]:
            continue
        ev = max(d["evals"], key=lambda e: (e["depth"], len(e["pvs"])))
        b, c, e, flip = encode_fen(fen)
        wps, moves, lines_j = [], [], []
        for pv in ev["pvs"][:K]:
            if not pv.get("line"):
                continue
            lines_j.append(line_indices(fen, pv["line"], flip))
            wp = pv_wp_white(pv)
            mv = pv["line"].split()[0]
            if mv in CASTLE_KING_TAKES_ROOK and b[uci_to_idx(mv, flip) // 64] == 6:
                mv = CASTLE_KING_TAKES_ROOK[mv]
            wps.append(1.0 - wp if flip else wp)
            moves.append(uci_to_idx(mv, flip))
        if not moves:
            continue
        best = max(wps)
        w = [math.exp((x - best) / POLICY_TAU) for x in wps]
        s = sum(w)
        # Multi-PV moves first (deduplicated), then the remaining legal moves.
        order, target, known = [], {}, {}
        for m, x, wp in zip(moves, w, wps):
            if m not in target:
                order.append(m)
                target[m], known[m] = x / s, wp
            else:
                target[m] += x / s
        legal = {uci_to_idx(mv.uci(), flip) for mv in chess.Board(fen).legal_moves}
        order += sorted(legal - set(order))
        order = order[:K_LEGAL]
        boards[j] = b
        aux[j] = (c, e)
        moves_a[j, : len(order)] = order
        probs[j, : len(order)] = [target.get(m, 0.0) for m in order]
        q[j, : len(order)] = [known.get(m, np.nan) for m in order]
        value[j] = wps[0]
        for p, li in enumerate(lines_j):
            pvl[j, p, : len(li)] = li
        j += 1
    return boards[:j], aux[:j], moves_a[:j], probs[:j], q[:j], value[:j], pvl[:j]


def chunks(stream, size):
    buf = []
    for line in stream:
        buf.append(line)
        if len(buf) == size:
            yield buf
            buf = []
    if buf:
        yield buf


def save(out, name, parts):
    cat = [np.concatenate(x) for x in zip(*parts)]
    tmp = os.path.join(out, name + ".tmp.npz")  # rename when complete, so uploaders never see partial shards
    np.savez(tmp, boards=cat[0], aux=cat[1], moves=cat[2], probs=cat[3], q=cat[4], value=cat[5], lines=cat[6])
    os.replace(tmp, os.path.join(out, name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/evals")
    ap.add_argument("--max", type=int, default=180_000_000)
    ap.add_argument("--shard", type=int, default=2_000_000)
    ap.add_argument("--val", type=int, default=100_000)
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--skip-lines", type=int, default=0, help="resume a dump that earlier runs consumed")
    ap.add_argument("--first-shard", type=int, default=0)
    ap.add_argument("--no-val", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    keys = puzzle_keys(args.puzzles)
    print(f"excluding {len(keys)} puzzle positions", flush=True)

    total, shard_i, buf, buf_n = 0, args.first_shard, [], 0
    val_done = args.no_val
    stream = itertools.islice(sys.stdin, args.skip_lines, None)
    with Pool(max(1, os.cpu_count() - 1), initializer=init_worker, initargs=(keys,)) as pool:
        for res in pool.imap(parse, chunks(stream, 20_000)):
            buf.append(res)
            buf_n += len(res[0])
            target = args.val if not val_done else args.shard
            if buf_n >= target:
                name = "val.npz" if not val_done else f"train_{shard_i:03d}.npz"
                save(args.out, name, buf)
                if val_done:
                    shard_i += 1
                    total += buf_n
                val_done = True
                print(f"wrote {name} ({buf_n}) total train {total}", flush=True)
                buf, buf_n = [], 0
                if total >= args.max:
                    break
        if buf and total < args.max:
            save(args.out, f"train_{shard_i:03d}.npz", buf)
            total += buf_n
    print(f"done: {total} train positions", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
