"""DeepMind's 9M searchless action-value model (Ruoss et al. 2024) as a batched engine for pt.play / pt.match.

Needs the searchless_chess repo importable as `searchless_chess` (set DM_SRC to the directory that holds it)
and the released checkpoint (DM_CKPT, the directory holding `6400000/params`). Move choice follows the
released ActionValueEngine exactly: argmax over legal moves of the expected win probability from the
128-bucket head, with moves that allow a repetition claim scored 0.5. Raw params, as the repo's engine
builder loads them.
"""

import os
import sys

import chess
import numpy as np

sys.path.insert(0, os.environ.get("DM_SRC", "dm/pkg"))


def _stub_data_deps():
    """The repo's constants.py imports apache_beam and grain for its data pipeline only; play needs neither."""
    import types

    class _Any:
        def __init__(self, *a, **k):
            pass

        def __getattr__(self, name):
            return _Any

    for name, sub in (("apache_beam", "coders"), ("grain", "python")):
        try:
            __import__(f"{name}.{sub}")
        except ImportError:
            m, s = types.ModuleType(name), types.ModuleType(f"{name}.{sub}")
            s.__getattr__ = lambda attr: _Any
            setattr(m, sub, s)
            sys.modules[name], sys.modules[f"{name}.{sub}"] = m, s


_stub_data_deps()

import jax  # noqa: E402
from jax import random as jrandom  # noqa: E402

import orbax.checkpoint as ocp  # noqa: E402

from searchless_chess.src import tokenizer, transformer, utils  # noqa: E402
from searchless_chess.src.engines import engine as dm_engine  # noqa: E402

BUCKETS = 128


def _build(ckpt_dir: str):
    cfg = transformer.TransformerConfig(
        vocab_size=utils.NUM_ACTIONS, output_size=BUCKETS, pos_encodings=transformer.PositionalEncodings.LEARNED,
        max_sequence_length=tokenizer.SEQUENCE_LENGTH + 2, num_heads=8, num_layers=8, embedding_dim=256,
        apply_post_ln=True, apply_qk_layernorm=False, use_causal_mask=False)
    pred = transformer.build_transformer_predictor(config=cfg)
    init = pred.initial_params(rng=jrandom.PRNGKey(1), targets=np.ones((1, 1), dtype=np.uint32))
    params = ocp.Checkpointer(ocp.PyTreeCheckpointHandler()).restore(
        os.path.abspath(os.path.join(ckpt_dir, "6400000", "params")), restore_args=ocp.checkpoint_utils.construct_restore_args(init))
    return jax.jit(pred.predict), params


class DMEngine:
    """Same interface as pt.engine.Engine.best_moves. avoid_repetition is ignored: the released engine
    already scores repetition-claim moves as a draw."""

    def __init__(self, ckpt_dir: str | None = None, batch: int = 512):
        self.predict, self.params = _build(ckpt_dir or os.environ.get("DM_CKPT", "dm/ckpt/9M"))
        _, self.values = utils.get_uniform_buckets_edges_values(BUCKETS)
        self.batch = batch
        self.n_params = sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(self.params))

    def _run(self, seqs: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(seqs), self.batch):
            chunk = seqs[i : i + self.batch]
            size = max(64, 1 << (len(chunk) - 1).bit_length())  # power-of-two shapes: a few compiles, little padding
            pad = size - len(chunk)
            x = np.pad(chunk, ((0, pad), (0, 0)))
            lp = np.asarray(self.predict(params=self.params, targets=x, rng=None)[:, -1])
            out.append(lp[: len(chunk)])
        return np.concatenate(out)

    def best_moves(self, boards, temperature: float = 0.0, rng=None, avoid_repetition: bool = False):
        if not boards:
            return []
        per, seqs = [], []
        for b in boards:
            moves = dm_engine.get_ordered_legal_moves(b)
            fen = tokenizer.tokenize(b.fen()).astype(np.int32)
            acts = np.array([[utils.MOVE_TO_ACTION[m.uci()]] for m in moves], dtype=np.int32)
            seqs.append(np.concatenate([np.repeat(fen[None], len(moves), 0), acts, np.zeros((len(moves), 1), np.int32)], 1))
            per.append(moves)
        win = np.exp(self._run(np.concatenate(seqs))) @ self.values
        out, k = [], 0
        for b, moves in zip(boards, per):
            w = win[k : k + len(moves)].copy()
            k += len(moves)
            for i, m in enumerate(moves):
                b.push(m)
                if b.is_fivefold_repetition() or b.can_claim_threefold_repetition():
                    w[i] = 0.5
                b.pop()
            if temperature > 0:
                p = np.exp((w - w.max()) / temperature)
                out.append(moves[(rng or np.random).choice(len(moves), p=p / p.sum())])
            else:
                out.append(moves[int(w.argmax())])
        return out
