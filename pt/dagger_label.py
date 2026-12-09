"""DAgger step 2: label positions with Stockfish multi-PV and write training shards.

    python -m pt.dagger_label dagger/r1_fens.txt --out dagger/r1 --prefix r1 --nodes 75000 --stockfish /opt/sf/stockfish

Each position is analysed with MultiPV 5 (one thread, fixed node budget), written as a Lichess-dump
style JSON line (white-POV cp/mate per PV), and converted by prep.parse, so the targets (soft policy
over the PV moves, per-move win probabilities, value) are built exactly like the Lichess shards.
The raw evaluations are kept in <out>/<prefix>_evals.jsonl.
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

import chess
import chess.engine
import numpy as np

import prep

W = {}


def init_worker(sf_path, nodes, multipv):
    W["sf"] = chess.engine.SimpleEngine.popen_uci(sf_path)
    W["sf"].configure({"Threads": 1, "Hash": 32})
    W["limit"], W["multipv"] = chess.engine.Limit(nodes=nodes), multipv


def label(fens):
    """-> (json lines, prep.parse arrays) for a chunk of FENs."""
    lines = []
    for fen in fens:
        board = chess.Board(fen)
        try:
            infos = W["sf"].analyse(board, W["limit"], multipv=W["multipv"])
        except chess.engine.EngineError:
            continue
        pvs = []
        for info in infos:
            if not info.get("pv") or "score" not in info:
                continue
            s = info["score"].white()
            pv = {"mate": s.mate()} if s.is_mate() else {"cp": s.score()}
            pv["line"] = " ".join(m.uci() for m in info["pv"][:8])
            pvs.append(pv)
        if pvs:
            lines.append(json.dumps({"fen": fen, "evals": [{"depth": infos[0].get("depth", 0), "pvs": pvs}]}))
    return lines, prep.parse(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fens")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="dagger")
    ap.add_argument("--nodes", type=int, default=75_000)
    ap.add_argument("--multipv", type=int, default=5)
    ap.add_argument("--shard", type=int, default=500_000)
    ap.add_argument("--val", type=int, default=50_000, help="first N labelled positions -> <prefix>_val.npz")
    ap.add_argument("--stockfish", default="stockfish")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--skip", default="", help="comma-separated shard names already done (resume)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fens = [l.strip() for l in open(args.fens) if l.strip()]
    # Fixed FEN ranges per shard (val first), so an interrupted run can resume by skipping finished shards.
    names, ranges = [f"{args.prefix}_val.npz"], [(0, min(args.val, len(fens)))]
    i, k = ranges[0][1], 0
    while i < len(fens):
        names.append(f"{args.prefix}_{k:03d}.npz"); ranges.append((i, min(i + args.shard, len(fens)))); i += args.shard; k += 1
    skip = set(args.skip.split(",")) if args.skip else set()
    t0 = time.time()
    with Pool(args.workers, initializer=init_worker, initargs=(args.stockfish, args.nodes, args.multipv)) as pool, open(
        os.path.join(args.out, f"{args.prefix}_evals.jsonl"), "a"
    ) as ev:
        for name, (a, b) in zip(names, ranges):
            if name in skip:
                print(f"skip {name} (already done)", flush=True)
                continue
            buf = []
            for lines, arrays in pool.imap(label, [fens[j : min(j + 500, b)] for j in range(a, b, 500)]):
                ev.write("\n".join(lines) + "\n")
                buf.append(arrays)
            prep.save(args.out, name, buf)
            print(f"wrote {name}: {sum(len(x[0]) for x in buf):,} positions (FENs {a:,}-{b:,} of {len(fens):,}, {time.time() - t0:.0f}s)", flush=True)
    print("LABEL_DONE", flush=True)


if __name__ == "__main__":
    main()
