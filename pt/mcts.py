"""PUCT Monte Carlo tree search on top of a Pawn model (AlphaZero / Leela style), reported separately from
the one-pass headline. The policy head gives each move's prior, the value head scores new leaves; no rollouts.

Many positions are searched in lockstep (all games of a match level, or all puzzles): each round runs one
simulation in every tree and sends all the new leaves through the network as one batch, so no virtual loss
is needed. Values are in [-1, 1] from the side to move. Inside the tree a repeated position (twofold, game
history included), stalemate, insufficient material and the fifty-move rule count as draws, checkmate as a loss
for the side to move.

    from pt.mcts import MCTSEngine; eng = MCTSEngine(load("data/models/l1_d14_ema"), sims=128)
    eng.best_moves(boards)  # same interface as pt.engine.Engine
"""

import chess
import numpy as np
import torch

from pawn.board import encode_fen
from pt.engine import Engine, legal_moves


class Node:
    __slots__ = ("moves", "P", "N", "W", "kids", "value", "terminal")

    def __init__(self, terminal=None):
        self.terminal = terminal  # None, or a fixed value from the side to move
        self.moves = None  # filled when the network has evaluated the node


def _terminal(b: chess.Board, root_ply: int):
    if b.is_checkmate():
        return -1.0
    if b.is_stalemate() or b.is_insufficient_material() or b.halfmove_clock >= 100:
        return 0.0
    if len(b.move_stack) > root_ply and b.is_repetition(2):
        return 0.0
    return None


class MCTSEngine:
    """sims: network evaluations per move (the root counts as one). c_puct: exploration weight.
    fpu: an unvisited move is valued at its parent's value minus this (Leela's first-play urgency).
    policy_temp: softmax temperature on the policy logits used as priors (>1 flattens them)."""

    def __init__(self, model, sims: int = 128, c_puct: float = 2.0, fpu: float = 0.3, policy_temp: float = 1.0,
                 batch: int = 1024):
        self.net = Engine(model, batch=batch)
        self.model = model
        self.sims, self.c_puct, self.fpu, self.policy_temp = sims, c_puct, fpu, policy_temp
        self.device = next(model.parameters()).device
        self.evals = 0

    @torch.no_grad()
    def _evaluate(self, encs):
        pieces = torch.tensor(np.stack([e[0] for e in encs]).astype(np.int64))
        aux = torch.tensor(np.array([(e[1], e[2]) for e in encs], dtype=np.int64))
        pol, val = [], []
        for i in range(0, len(encs), self.net.batch):
            out = self.model(pieces[i : i + self.net.batch].to(self.device), aux[i : i + self.net.batch].to(self.device))
            pol.append(out[0].float().cpu().numpy())
            val.append(torch.sigmoid(out[1].float()).cpu().numpy())
        self.evals += len(encs)
        return np.concatenate(pol), 2.0 * np.concatenate(val) - 1.0

    def _expand(self, node, legal, logits, value):
        node.moves = [mv for _, mv in legal]
        lg = logits[[i for i, _ in legal]] / self.policy_temp
        p = np.exp(lg - lg.max())
        node.P = p / p.sum()
        node.N = np.zeros(len(legal), np.int32)
        node.W = np.zeros(len(legal), np.float64)
        node.kids = [None] * len(legal)
        node.value = float(value)

    def _select(self, node):
        n = node.N.sum()
        parent_q = (node.value + node.W.sum()) / (n + 1)  # W is already from this node's side to move
        q = np.where(node.N > 0, node.W / np.maximum(node.N, 1), parent_q - self.fpu)
        u = self.c_puct * node.P * np.sqrt(n + 1) / (1 + node.N)
        return int(np.argmax(q + u))

    def search(self, boards):
        """-> roots (with visit counts), for boards that each have at least one legal move."""
        roots = [Node() for _ in boards]
        plies = [len(b.move_stack) for b in boards]
        encs = [encode_fen(b.fen()) for b in boards]
        pol, val = self._evaluate(encs)
        for r, b, e, lg, v in zip(roots, boards, encs, pol, val):
            self._expand(r, legal_moves(b, e[3]), lg, v)
        for _ in range(self.sims - 1):
            pending = []  # (path, leaf node, enc, legal)
            for r, b, ply in zip(roots, boards, plies):
                if len(r.moves) == 1:
                    continue
                node, path = r, []
                while True:
                    a = self._select(node)
                    path.append((node, a))
                    b.push(node.moves[a])
                    kid = node.kids[a]
                    if kid is None:
                        t = _terminal(b, ply)
                        kid = node.kids[a] = Node(t)
                        if t is None:
                            e = encode_fen(b.fen())
                            pending.append((path, kid, e, legal_moves(b, e[3])))
                        break
                    if kid.terminal is not None:
                        break
                    node = kid
                for _ in path:
                    b.pop()
                if kid.terminal is not None:
                    self._backup(path, kid.terminal)
            if not pending:
                if all(len(r.moves) == 1 for r in roots):
                    break
                continue
            pol, val = self._evaluate([p[2] for p in pending])
            for (path, kid, _, legal), lg, v in zip(pending, pol, val):
                self._expand(kid, legal, lg, v)
                self._backup(path, kid.value)
        return roots

    @staticmethod
    def _backup(path, value):
        """value: from the side to move at the leaf; each parent sees it negated."""
        for node, a in reversed(path):
            value = -value
            node.N[a] += 1
            node.W[a] += value

    def best_moves(self, boards, temperature: float = 0.0, rng=None, avoid_repetition: bool = False):
        """Same interface as Engine.best_moves. temperature > 0 (opening variety) falls back to sampling the
        policy; repetition is handled inside the search (a repeat is a draw), so avoid_repetition is ignored."""
        if not boards:
            return []
        if temperature > 0:
            return self.net.best_moves(boards, temperature, rng, avoid_repetition)
        out = []
        for r in self.search(boards):
            out.append(r.moves[int(np.argmax(r.N + 1e-3 * r.P))])  # most visits; the prior breaks ties (sims=1 -> policy)
        return out
