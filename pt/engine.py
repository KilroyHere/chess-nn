"""Batched move selection with legal-move masking (no search), and DeepMind-protocol puzzle scoring."""

import csv

import chess
import numpy as np
import torch

from pawn.board import encode_fen, uci_to_idx


def legal_moves(board: chess.Board, flip: bool):
    """(idx, move) pairs; under-promotions share the queen's from/to slot, so they are dropped."""
    return [(uci_to_idx(mv.uci(), flip), mv) for mv in board.legal_moves if not mv.promotion or mv.promotion == chess.QUEEN]


class Engine:
    """use_q: pick moves by the action-value head instead of the policy head. iters: core repeats of a
    recurrent model (default: the model's own)."""

    def __init__(self, model, batch: int = 1024, use_q: bool = False, iters: int | None = None):
        self.model, self.batch, self.use_q = model, batch, use_q
        self.kw = {"iters": iters} if iters and getattr(model.cfg, "core", 0) else {}
        self.device = next(model.parameters()).device

    @torch.no_grad()
    def logits(self, boards):
        """-> move scores (B,4096), value win probability (B,), flips"""
        enc = [encode_fen(b.fen()) for b in boards]
        pieces = torch.tensor(np.stack([e[0] for e in enc]).astype(np.int64))
        aux = torch.tensor(np.array([(e[1], e[2]) for e in enc], dtype=np.int64))
        pol, val = [], []
        for i in range(0, len(boards), self.batch):
            out = self.model(pieces[i : i + self.batch].to(self.device), aux[i : i + self.batch].to(self.device), with_q=self.use_q,
                             **self.kw)
            pol.append((out[2] if self.use_q else out[0]).float().cpu().numpy())
            val.append(torch.sigmoid(out[1].float()).cpu().numpy())
        return np.concatenate(pol), np.concatenate(val), [e[3] for e in enc]

    def best_moves(self, boards, temperature: float = 0.0, rng=None, avoid_repetition: bool = False):
        """avoid_repetition: when the value head says we're winning, skip moves that repeat a position
        (the model can't see game history, so it otherwise drifts into repetition draws)."""
        if not boards:
            return []
        pol, val, flips = self.logits(boards)
        out = []
        for b, lg, v, flip in zip(boards, pol, val, flips):
            legal = legal_moves(b, flip)
            if avoid_repetition and v > 0.6:
                fresh = []
                for i, mv in legal:
                    b.push(mv)
                    if not b.is_repetition(2):
                        fresh.append((i, mv))
                    b.pop()
                legal = fresh or legal
            scores = lg[[i for i, _ in legal]]
            if temperature > 0:
                p = np.exp((scores - scores.max()) / temperature)
                k = (rng or np.random).choice(len(legal), p=p / p.sum())
            else:
                k = int(scores.argmax())
            out.append(legal[k][1])
        return out


def puzzle_accuracy(engine: Engine, path: str = "data/puzzles.csv", limit: int | None = None, per_puzzle: dict | None = None):
    """Moves[0] is the opponent's move; the model plays every odd ply and must match the solution
    exactly, except that any mating move also counts as solved. per_puzzle, if given, receives the
    puzzle ids, ratings and solved flags (for per-theme and per-puzzle comparisons later)."""
    was_training = engine.model.training
    engine.model.eval()
    with open(path) as f:
        rows = list(csv.DictReader(f))[:limit]
    boards = [chess.Board(r["FEN"]) for r in rows]
    moves = [r["Moves"].split() for r in rows]
    solved = [None] * len(rows)
    ply = 0
    while True:
        active = [i for i in range(len(rows)) if solved[i] is None]
        if not active:
            break
        need = []
        for i in active:
            if ply >= len(moves[i]):
                solved[i] = True
            elif ply % 2 == 0:
                boards[i].push_uci(moves[i][ply])
            else:
                need.append(i)
        for i, mv in zip(need, engine.best_moves([boards[i] for i in need])):
            boards[i].push(mv)
            if mv.uci() != moves[i][ply]:
                solved[i] = boards[i].is_checkmate()
        ply += 1
    engine.model.train(was_training)
    ratings = np.array([int(r["Rating"]) for r in rows])
    solved = np.array(solved, dtype=bool)
    if per_puzzle is not None:
        per_puzzle.update(ids=np.array([r.get("PuzzleId", str(i)) for i, r in enumerate(rows)]), ratings=ratings, solved=solved)
    bands = {}
    for lo in range(0, 3200, 400):
        m = (ratings >= lo) & (ratings < lo + 400)
        if m.any():
            bands[f"{lo}-{lo + 399}"] = (float(solved[m].mean()), int(m.sum()))
    return float(solved.mean()), bands
