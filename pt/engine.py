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
    recurrent model (default: the model's own). steps: denoising passes of a "diffuse" model (default: the
    model's own); use_line: a diffuse model plays its main line's first move token instead of the policy head;
    commit_first=False: a diffuse model never unmasks the PVs' first moves (see Pawn.denoise)."""

    def __init__(self, model, batch: int = 1024, use_q: bool = False, iters: int | None = None,
                 lookahead: int = 0, la_weight: float = 2.0, steps: int | None = None, use_line: bool = False,
                 commit_first: bool = True):
        """lookahead: 0 = policy argmax (one forward pass per move). k > 0 = one-ply lookahead over the top k
        policy moves (k >= 218 means every legal move): each child position goes through the value head, and
        the move with the highest log policy + la_weight * logit(our win probability after it) is played."""
        self.model, self.batch, self.use_q = model, batch, use_q
        self.lookahead, self.la_weight = lookahead, la_weight
        self.kw = {"iters": iters} if iters and getattr(model.cfg, "core", 0) else {}
        self.diffuse = getattr(model.cfg, "line_mode", "none") == "diffuse"
        if steps and self.diffuse:
            self.kw["steps"] = steps
        if not commit_first:
            assert self.diffuse, "commit_first is for diffuse models"
            self.kw["commit_first"] = False
        assert not use_line or self.diffuse, "use_line needs a diffuse model"
        self.use_line = use_line
        self.device = next(model.parameters()).device

    @torch.no_grad()
    def logits(self, boards):
        """-> move scores (B,4096), value win probability (B,), flips"""
        enc = [encode_fen(b.fen()) for b in boards]
        pieces = torch.tensor(np.stack([e[0] for e in enc]).astype(np.int64))
        aux = torch.tensor(np.array([(e[1], e[2]) for e in enc], dtype=np.int64))
        pol, val = [], []
        for i in range(0, len(boards), self.batch):
            if self.use_line:
                d = self.model.denoise(pieces[i : i + self.batch].to(self.device), aux[i : i + self.batch].to(self.device),
                                       self.kw.get("steps"), commit_first=self.kw.get("commit_first", True))
                pol.append(d["line0"].float().cpu().numpy())
                val.append(torch.sigmoid(d["out"][1].float()).cpu().numpy())
                continue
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
            if self.lookahead and temperature == 0:
                out.append((b, legal, scores))
                continue
            if temperature > 0:
                p = np.exp((scores - scores.max()) / temperature)
                k = (rng or np.random).choice(len(legal), p=p / p.sum())
            else:
                k = int(scores.argmax())
            out.append(legal[k][1])
        return self._lookahead(out) if self.lookahead else out

    def _lookahead(self, items):
        """items: moves already chosen, or (board, legal, policy scores) to resolve with the value head."""
        kids, owner, cands = [], [], {}
        for n, it in enumerate(items):
            if isinstance(it, chess.Move):
                continue
            b, legal, sc = it
            top = np.argsort(-sc)[: self.lookahead]
            lp = sc[top] - np.logaddexp.reduce(sc)
            win = np.full(len(top), np.nan)
            for j, t in enumerate(top):
                b.push(legal[t][1])
                if b.is_checkmate():
                    win[j] = 1.0
                elif b.is_stalemate() or b.is_insufficient_material() or b.can_claim_threefold_repetition():
                    win[j] = 0.5
                else:
                    kids.append(b.copy(stack=False))
                    owner.append((n, j))
                b.pop()
            cands[n] = (legal, top, lp, win)
        if kids:
            _, v, _ = self.logits(kids)
            for (n, j), vk in zip(owner, v):
                cands[n][3][j] = 1.0 - vk  # the child's value is the opponent's win probability
        out = list(items)
        for n, (legal, top, lp, win) in cands.items():
            w = np.clip(win, 1e-4, 1 - 1e-4)
            out[n] = legal[top[int(np.argmax(lp + self.la_weight * np.log(w / (1 - w))))]][1]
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
