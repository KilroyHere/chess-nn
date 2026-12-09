"""Convert DeepMind ChessBench action-value .bag files into Pawn shards (same format as prep.py).

    python -m pt.prep_chessbench --out data/cb --puzzles data/puzzles.csv bags/*.bag

The test bag holds complete positions: every legal move of a position, with Stockfish 16's win
probability for the side to move after playing it. Per position we keep up to K_LEGAL moves (best
first), a soft policy target softmax((q - max q) / tau) over all of them, the per-move win
probabilities, and value = max q.

The train bags do NOT: the 15B training pairs are shuffled across all 2,148 files, so a train file
holds about one (position, move) pair per position. Convert those with --av-only: probs are left at
zero and value at NaN (train.py skips both), so they only supervise the action-value head.
"""

import argparse
import math
import os
import struct
from multiprocessing import Pool

import numpy as np

from pawn.board import encode_fen, fen_key, uci_to_idx
from prep import K_LEGAL, PAD, POLICY_TAU, puzzle_keys

EXCLUDE: set = set()


def init_worker(keys):
    global EXCLUDE
    EXCLUDE = keys


def read_records(path):
    """Yields (fen bytes, move bytes, win_prob) from a bag: records, int64 end offsets, index start."""
    with open(path, "rb") as f:
        data = f.read()
    (start,) = struct.unpack("<Q", data[-8:])
    ends = np.frombuffer(data, dtype="<i8", offset=start, count=(len(data) - start) // 8 - 1)
    a = 0
    for b in ends.tolist():
        # Beam TupleCoder(StrUtf8, StrUtf8, Float); FEN and move lengths are < 128, so 1-byte varints.
        n = data[a]
        fen = data[a + 1 : a + 1 + n]
        i = a + 1 + n
        m = data[i]
        mv = data[i + 1 : i + 1 + m]
        (wp,) = struct.unpack_from(">d", data, i + 1 + m)
        yield fen, mv, wp
        a = b


def convert(args):
    path, out_path, tau, av_only = args
    groups = {}
    for fen, mv, wp in read_records(path):
        groups.setdefault(fen, []).append((mv, wp))
    n = len(groups)
    boards = np.zeros((n, 64), np.uint8)
    aux = np.zeros((n, 2), np.uint8)
    moves_a = np.full((n, K_LEGAL), PAD, np.uint16)
    probs = np.zeros((n, K_LEGAL), np.float16)
    q = np.full((n, K_LEGAL), np.nan, np.float16)
    value = np.zeros(n, np.float16)
    j = skipped = 0
    for fen_b, mvs in groups.items():
        fen = fen_b.decode()
        if fen_key(fen) in EXCLUDE:
            skipped += 1
            continue
        b, c, e, flip = encode_fen(fen)
        best = {}
        for mv_b, wp in mvs:
            mv = mv_b.decode()
            idx = uci_to_idx(mv, flip)
            # Under-promotions share the queen's from/to slot and the engine always queens: keep the queen's value.
            if idx not in best or (len(mv) == 5 and mv[4] == "q"):
                best[idx] = wp
        items = sorted(best.items(), key=lambda t: -t[1])[:K_LEGAL]
        top = items[0][1]
        w = [math.exp((x - top) / tau) for _, x in items]
        s = sum(w)
        k = len(items)
        boards[j], aux[j] = b, (c, e)
        moves_a[j, :k] = [i for i, _ in items]
        q[j, :k] = [x for _, x in items]
        if av_only:
            value[j] = np.nan
        else:
            probs[j, :k] = [x / s for x in w]
            value[j] = top
        j += 1
    (np.savez_compressed if av_only else np.savez)(out_path + ".tmp.npz", boards=boards[:j], aux=aux[:j], moves=moves_a[:j], probs=probs[:j], q=q[:j], value=value[:j])
    os.replace(out_path + ".tmp.npz", out_path)
    return out_path, j, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bags", nargs="+")
    ap.add_argument("--out", default="data/cb")
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--tau", type=float, default=POLICY_TAU)
    ap.add_argument("--prefix", default="train")
    ap.add_argument("--av-only", action="store_true", help="train bags: action-value pairs only (see module doc)")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    keys = puzzle_keys(args.puzzles)
    jobs = [(p, os.path.join(args.out, f"{args.prefix}_{os.path.basename(p).split('.')[0]}.npz"), args.tau, args.av_only) for p in args.bags]
    with Pool(args.workers, initializer=init_worker, initargs=(keys,)) as pool:
        for out, n, skipped in pool.imap_unordered(convert, jobs):
            print(f"wrote {out}: {n} positions ({skipped} puzzle positions excluded)", flush=True)


if __name__ == "__main__":
    main()
