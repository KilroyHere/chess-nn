"""Weight-space study: fit positions from the head of the public Lichess evaluation dump.

    PYTHONPATH=. python tools/ws_data.py head.jsonl data/ws/fit.npz

Same parsing and targets as prep.py. Drops puzzle positions, every board that occurs anywhere in data/lichess/val.npz
(dev, test and reserve; that file was itself cut from the head of an older dump) and duplicate boards.
"""
import sys
from multiprocessing import Pool

import numpy as np

from prep import chunks, init_worker, parse, puzzle_keys

if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    with Pool(4, initializer=init_worker, initargs=(puzzle_keys("data/puzzles.csv"),)) as pool, open(src) as f:
        parts = list(pool.imap(parse, chunks(f, 10_000)))
    boards, aux, moves, probs, q, value, _ = (np.concatenate(x) for x in zip(*parts))
    seen = {r.tobytes() for r in np.load("data/lichess/val.npz")["boards"]}
    n_val, keep = len(seen), []
    hits = 0
    for i, r in enumerate(boards):
        k = r.tobytes()
        if k in seen:
            hits += 1
            continue
        seen.add(k)
        keep.append(i)
    keep = np.random.default_rng(0).permutation(np.array(keep))
    np.savez(out, boards=boards[keep], aux=aux[keep], moves=moves[keep], probs=probs[keep], q=q[keep], value=value[keep])
    print(f"parsed {len(boards)}, dropped {hits} (in val or duplicate), kept {len(keep)}")
