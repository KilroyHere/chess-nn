"""Expert-iteration labels: run PUCT search (pt/mcts.py) on training positions and store its visit
distribution as a distillation target, in pt/teacher_label.py's format.

    python -m pt.mcts_label data/models/l1_d14_ema --sims 32 --n 500000 --out-shards data/xi --out-teacher data/xi_t \
        data/lichess/train_100.npz ...

For each input shard, takes --n rows (seeded random subset), writes <out-shards>/<name>.npz with those rows
(boards, aux, moves, probs, q, value as in the shard) and <out-teacher>/<name>.npz holding "tprobs"
(N, K_LEGAL) float16: the root visit fractions over the row's stored move slots. pt.train reads them with
--train <out-shards>/*.npz --teacher-dir <out-teacher>.

Positions are stored from the side to move (pawn/board.py), so each one is rebuilt as a board with the side
to move as White: the encoding, and so the network's view, is the same. Game history is not stored, so the
search starts without repetition history and with a zero fifty-move counter. --workers processes each search
a slice in lockstep batches of --trees positions.
"""

import argparse
import os
import time
import zlib

import chess
import numpy as np
import torch

from pawn.board import PIECES, uci_to_idx


def decode(board, aux):
    """(64 piece codes, (castle, ep)) from the side to move -> chess.Board with that side as White."""
    b = chess.Board(None)
    for sq, code in enumerate(board):
        if code:
            own = bool(code <= 6)
            b.set_piece_at(int(sq), chess.Piece(chess.PIECE_SYMBOLS.index(PIECES[(code - 1) % 6].lower()), own))
    castle, ep = int(aux[0]), int(aux[1])
    rights = "".join(c for bit, c in zip((1, 2, 4, 8), "KQkq") if castle & bit)
    b.set_castling_fen(rights or "-")
    b.turn = chess.WHITE
    if ep:
        b.ep_square = chess.square(ep - 1, 5)
    return b


def label(args, model, boards, aux, moves):
    from pt.mcts import MCTSEngine

    eng = MCTSEngine(model, sims=args.sims, c_puct=args.cpuct, fpu=args.fpu)
    out = np.zeros(moves.shape, np.float16)
    for i in range(0, len(boards), args.trees):
        bs = [decode(boards[j], aux[j]) for j in range(i, min(i + args.trees, len(boards)))]
        ok = [k for k, b in enumerate(bs) if b.is_valid() and any(True for _ in b.legal_moves)]
        roots = eng.search([bs[k] for k in ok]) if ok else []
        for k, r in zip(ok, roots):
            visits = r.N.astype(np.float64)
            dist = visits / visits.sum() if visits.sum() > 0 else r.P  # one legal move: no simulations ran
            slot = {int(m): s for s, m in enumerate(moves[i + k]) if m != 65535}
            for mv, p in zip(r.moves, dist):
                s = slot.get(uci_to_idx(mv.uci(), False))
                if s is not None:
                    out[i + k, s] = p
            tot = out[i + k].astype(np.float32).sum()
            if tot > 0:
                out[i + k] = (out[i + k].astype(np.float32) / tot).astype(np.float16)
    return out


def work(args, path, rows, part, nparts):
    """Label rows[part::nparts] of one shard; returns (row indices, tprobs)."""
    from pt.model import load

    torch.set_num_threads(max(1, args.threads))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load(args.model, dev)
    model.eval()
    sel = rows[part::nparts]
    with np.load(path) as z:
        return sel, label(args, model, z["boards"][sel], z["aux"][sel], z["moves"][sel])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--sims", type=int, default=32)
    ap.add_argument("--cpuct", type=float, default=2.0)
    ap.add_argument("--fpu", type=float, default=0.3)
    ap.add_argument("--n", type=int, default=500_000, help="rows taken from each shard")
    ap.add_argument("--trees", type=int, default=2048, help="positions searched in lockstep per batch")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1, help="torch threads per worker")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-shards", required=True)
    ap.add_argument("--out-teacher", required=True)
    args = ap.parse_args()
    import multiprocessing as mp

    os.makedirs(args.out_shards, exist_ok=True)
    os.makedirs(args.out_teacher, exist_ok=True)
    ctx = mp.get_context("spawn")
    for path in args.shards:
        name = os.path.basename(path)
        dst_s, dst_t = os.path.join(args.out_shards, name), os.path.join(args.out_teacher, name)
        if os.path.exists(dst_s) and os.path.exists(dst_t):
            continue
        t0 = time.time()
        with np.load(path) as z:
            n_all = len(z["value"])
        rows = np.sort(np.random.default_rng([args.seed, zlib.crc32(name.encode())]).choice(n_all, min(args.n, n_all), replace=False))
        with ctx.Pool(args.workers) as pool:
            parts = pool.starmap(work, [(args, path, rows, p, args.workers) for p in range(args.workers)])
        tp = np.zeros((len(rows), 64), np.float16)
        pos = {int(r): i for i, r in enumerate(rows)}
        for sel, out in parts:
            tp[[pos[int(r)] for r in sel]] = out
        with np.load(path) as z:
            sub = {k: z[k][rows] for k in z.files}
        empty = tp.astype(np.float32).sum(1) == 0  # boards python-chess rejects (rare): keep the Stockfish target
        tp[empty] = sub["probs"][empty]
        np.savez_compressed(dst_s + ".tmp.npz", **sub)
        os.replace(dst_s + ".tmp.npz", dst_s)
        np.savez_compressed(dst_t + ".tmp.npz", tprobs=tp)
        os.replace(dst_t + ".tmp.npz", dst_t)
        print(f"{name}: {len(rows):,} positions x {args.sims} sims, {len(rows) / (time.time() - t0):.0f} pos/s", flush=True)


if __name__ == "__main__":
    main()
