"""Train Pawn on preprocessed Stockfish evaluations.

    uv run train.py --name pawn1m_180m --positions 180000000
"""

import argparse
import glob
import json
import os
import time
from dataclasses import asdict
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_map, tree_map_with_path

from pawn.engine import Engine, puzzle_accuracy
from pawn.model import Config, Pawn, count_params, save

PAD = 65535


def load_split(paths):
    """Fills preallocated arrays shard by shard so peak memory stays near the final size."""
    sizes = []
    for p in paths:
        with np.load(p) as z:
            sizes.append(len(z["value"]))
    with np.load(paths[0]) as z:
        out = {k: np.empty((sum(sizes),) + z[k].shape[1:], z[k].dtype) for k in z.files}
    pos = 0
    for p, n in zip(paths, sizes):
        with np.load(p) as z:
            for k in out:
                out[k][pos : pos + n] = z[k]
        pos += n
    out["pol_idx"][out["pol_idx"] == PAD] = 0
    return out


def batch(data, idx):
    return (
        mx.array(data["boards"][idx].astype(np.int32)),
        mx.array(data["aux"][idx].astype(np.int32)),
        mx.array(data["pol_idx"][idx].astype(np.int32)),
        mx.array(data["pol_p"][idx].astype(np.float32)),
        mx.array(data["value"][idx].astype(np.float32)),
        mx.array(np.unpackbits(data["legal"][idx], axis=1).astype(bool)),
    )


def losses(model, boards, aux, pol_idx, pol_p, value, legal, mask=True):
    """mask=True restricts the policy softmax to legal moves (always on for validation,
    since play masks illegal moves too; optional for training)."""
    pol, v = model(boards, aux)
    pol = pol.astype(mx.float32)
    if mask:
        pol = mx.where(legal, pol, -1e9)
    v = v.astype(mx.float32)
    logp = pol - mx.logsumexp(pol, axis=-1, keepdims=True)
    pl = -(mx.take_along_axis(logp, pol_idx, axis=-1) * pol_p).sum(-1).mean()
    vl = nn.losses.binary_cross_entropy(v, value, with_logits=True).mean()
    acc = (mx.argmax(pol, axis=-1) == pol_idx[:, 0]).astype(mx.float32).mean()
    return pl, vl, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pawn1m")
    ap.add_argument("--data", default="data/evals")
    ap.add_argument("--positions", type=int, default=180_000_000, help="training samples seen")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--adam-lr", type=float, default=3e-3)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--decay-frac", type=float, default=0.25)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--puzzles-every", type=int, default=10000)
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--no-gab", action="store_true")
    ap.add_argument("--mlp-mult", type=float, default=2.0)
    ap.add_argument("--gab-templates", type=int, default=16)
    ap.add_argument("--rel-bias", action="store_true")
    ap.add_argument("--legal-mask", action="store_true", help="mask illegal moves in the training policy loss")
    ap.add_argument("--ema", type=float, default=0.998, help="EMA decay; final metrics are reported for raw and EMA weights")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    args = ap.parse_args()

    mx.random.seed(args.seed)
    cfg = Config(
        dim=args.dim, layers=args.layers, heads=args.heads, gab=not args.no_gab, mlp_mult=args.mlp_mult,
        gab_templates=args.gab_templates, rel_bias=args.rel_bias,
    )
    model = Pawn(cfg)
    n_params = count_params(model)
    print(f"{args.name}: {n_params:,} params {asdict(cfg)}", flush=True)

    shards = sorted(glob.glob(os.path.join(args.data, "train_*.npz")))
    train = load_split(shards)
    val = load_split([os.path.join(args.data, "val.npz")])
    n_train = len(train["value"])
    print(f"train {n_train:,} positions from {len(shards)} shards, val {len(val['value']):,}", flush=True)

    steps = args.positions // args.batch
    decay_start = int(steps * (1 - args.decay_frac))

    def schedule(base):
        warm = optim.linear_schedule(0.0, base, args.warmup)
        const = optim.linear_schedule(base, base, decay_start - args.warmup)
        decay = optim.linear_schedule(base, 0.0, steps - decay_start)
        return optim.join_schedules([warm, const, decay], [args.warmup, decay_start])

    opt = optim.MultiOptimizer(
        [optim.Muon(schedule(args.muon_lr), weight_decay=0.0), optim.AdamW(schedule(args.adam_lr), weight_decay=0.0)],
        [lambda path, w: path.startswith("blocks") and w.ndim == 2],
    )

    master = model.parameters()

    def compute_dtype(params):
        low = lambda path, x: x.astype(mx.bfloat16) if path.startswith(("blocks", "templates")) else x
        return tree_map_with_path(low, params)

    model.update(compute_dtype(master))

    def loss_fn(model, *b):
        pl, vl, acc = losses(model, *b, mask=args.legal_mask)
        return pl + args.value_weight * vl, (pl, vl, acc)

    grad_fn = nn.value_and_grad(model, loss_fn)

    class State:
        pass

    st = State()
    st.master = master
    st.ema = tree_map(lambda x: x, master)
    state = [model.state, opt.state, st.__dict__]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(*b):
        (_, aux), g = grad_fn(model, *b)
        g = tree_map(lambda x: x.astype(mx.float32), g)
        st.master = opt.apply_gradients(g, st.master)
        st.ema = tree_map(lambda e, m: args.ema * e + (1 - args.ema) * m, st.ema, st.master)
        model.update(compute_dtype(st.master))
        return aux

    eval_fn = mx.compile(lambda *b: losses(model, *b), inputs=[model.state])

    def evaluate():
        tot = np.zeros(3)
        n = 0
        for i in range(0, len(val["value"]), 2048):
            r = eval_fn(*batch(val, np.arange(i, min(i + 2048, len(val["value"])))))
            k = min(2048, len(val["value"]) - i)
            tot += np.array([float(x) for x in r]) * k
            n += k
        return tot / n

    os.makedirs(args.out, exist_ok=True)
    log = open(f"{args.out}/{args.name}.log.jsonl", "a")
    log.write(json.dumps({"config": vars(args), "params": n_params}) + "\n")
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_train)
    pos = 0
    t0 = time.time()
    run = np.zeros(3)
    r = run
    best_val = float("inf")
    for it in range(1, steps + 1):
        if pos + args.batch > n_train:
            perm = rng.permutation(n_train)
            pos = 0
        idx = np.sort(perm[pos : pos + args.batch])
        pos += args.batch
        out = step(*batch(train, idx))
        mx.eval(out, st.master, st.ema)
        run += np.array([float(x) for x in out])
        if it % 200 == 0:
            el = time.time() - t0
            r = run / 200
            run[:] = 0
            print(
                f"step {it}/{steps} pol {r[0]:.3f} val {r[1]:.4f} acc {r[2]:.3f} "
                f"{it * args.batch / el:.0f} pos/s eta {(steps - it) * el / it / 60:.0f}m",
                flush=True,
            )
        if it % args.eval_every == 0 or it == steps:
            pl, vl, acc = evaluate()
            rec = {"step": it, "seen": it * args.batch, "val_pol": pl, "val_value": vl, "val_acc": acc, "train": list(r),
                   "pos_per_s": it * args.batch / (time.time() - t0)}
            if pl < best_val:
                best_val = pl
                save(model, f"{args.out}/{args.name}_best")
            if it % args.puzzles_every == 0 or it == steps:
                save(model, f"{args.out}/{args.name}")
                limit = None if it == steps else 1000
                rec["puzzles"], rec["puzzle_bands"] = puzzle_accuracy(Engine(model), path=args.puzzles, limit=limit)
            if it == steps:
                model.update(compute_dtype(st.ema))
                epl, evl, eacc = evaluate()
                rec["ema"] = {"val_pol": epl, "val_value": evl, "val_acc": eacc}
                rec["ema"]["puzzles"], rec["ema"]["puzzle_bands"] = puzzle_accuracy(Engine(model), path=args.puzzles)
                save(model, f"{args.out}/{args.name}_ema")
                model.update(compute_dtype(st.master))
            print("EVAL", json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
    save(model, f"{args.out}/{args.name}")


if __name__ == "__main__":
    main()
