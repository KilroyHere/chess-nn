// Move selection, ported from pt/engine.py (one pass, top-k lookahead) and pt/mcts.py (PUCT search).
import { Chess } from "./vendor/chess.js";
import { encode, legalMoves, net } from "./net.js";

export const mv = (m) => ({ from: m.from, to: m.to, promotion: m.promotion });
const posKey = (fen) => fen.split(" ").slice(0, 4).join(" ");

function softmax(xs, temp = 1) {
  const m = Math.max(...xs);
  const e = xs.map((x) => Math.exp((x - m) / temp));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
}

const logsumexp = (xs) => { const m = Math.max(...xs); return m + Math.log(xs.reduce((a, x) => a + Math.exp(x - m), 0)); };

/** A copy of the game with its move history (repetition checks need it). */
function clone(game) {
  const g = new Chess();
  const hist = game.history({ verbose: true });
  const start = hist.length ? hist[0].before : game.fen();
  g.load(start);
  for (const m of hist) g.move(mv(m));
  return g;
}

function repetitionCounts(game) {
  const c = new Map();
  const hist = game.history({ verbose: true });
  const add = (f) => { const k = posKey(f); c.set(k, (c.get(k) || 0) + 1); };
  if (hist.length) add(hist[0].before);
  for (const m of hist) add(m.after);
  if (!hist.length) add(game.fen());
  return c;
}

/**
 * The network's read of the current position: legal moves with their policy probability, win/draw/loss.
 * -> {moves: [{m, idx, logit, p}] sorted by p, win, wdl, flip, ms}
 */
export async function analyse(model, game) {
  await net.load(model); // the timing below is the forward pass only, not the download
  const t0 = performance.now();
  const e = encode(game);
  const [r] = await net.evaluate(model, [e]);
  const legal = legalMoves(game, e.flip);
  const logits = legal.map((x) => r.policy[x.idx]);
  const ps = legal.length ? softmax(logits) : [];
  const moves = legal.map((x, i) => ({ ...x, logit: logits[i], p: ps[i] })).sort((a, b) => b.p - a.p);
  // policy: all 4,096 from-to scores (side-to-move frame), illegal pairs included.
  return { moves, win: r.win, wdl: r.wdl, flip: e.flip, policy: r.policy, ms: performance.now() - t0 };
}

/** pt/engine.py's repetition filter: when winning (> 0.6), skip moves that repeat a position. */
function freshMoves(game, a) {
  if (a.win <= 0.6) return a.moves;
  const counts = repetitionCounts(game);
  const fresh = a.moves.filter(({ m }) => {
    game.move(mv(m));
    const rep = (counts.get(posKey(game.fen())) || 0) >= 1;
    game.undo();
    return !rep;
  });
  return fresh.length ? fresh : a.moves;
}

export async function onePass(model, game, a) {
  a = a || await analyse(model, game);
  const moves = freshMoves(game, a);
  return { move: moves.reduce((b, x) => (x.logit > b.logit ? x : b)).m, analysis: a };
}

/** One-ply lookahead over the top k policy moves, scored log p + w * logit(win after the move). */
export async function lookahead(model, game, k = 5, w = 2, a) {
  a = a || await analyse(model, game);
  const moves = freshMoves(game, a);
  const lse = logsumexp(moves.map((x) => x.logit));
  const top = [...moves].sort((x, y) => y.logit - x.logit).slice(0, k);
  const g = clone(game);
  const kids = [], cands = [];
  for (const x of top) {
    g.move(mv(x.m));
    let win = null;
    if (g.isCheckmate()) win = 1;
    else if (g.isStalemate() || g.isInsufficientMaterial() || g.isThreefoldRepetition()) win = 0.5;
    else kids.push({ c: cands.length, e: encode(g) });
    cands.push({ ...x, lp: x.logit - lse, win });
    g.undo();
  }
  if (kids.length) {
    const rs = await net.evaluate(model, kids.map((k) => k.e));
    kids.forEach((k, i) => { cands[k.c].win = 1 - rs[i].win; });
  }
  for (const c of cands) {
    const p = Math.min(Math.max(c.win, 1e-4), 1 - 1e-4);
    c.score = c.lp + w * Math.log(p / (1 - p));
  }
  const best = cands.reduce((b, x) => (x.score > b.score ? x : b));
  return { move: best.m, analysis: a, candidates: cands };
}

class Node {
  constructor(terminal = null) { this.terminal = terminal; this.moves = null; }
}

/**
 * PUCT search as in pt/mcts.py: priors from the policy, leaves valued by the value head, no rollouts.
 * Inside the tree a repeated position (twofold, game history included), stalemate, insufficient
 * material and the fifty-move rule are draws, checkmate a loss for the side to move.
 * onProgress(sims done, root) is called as the search runs.
 */
export async function mcts(model, game, { sims = 128, cpuct = 2, fpu = 0.3, onProgress, cancelled } = {}) {
  const g = clone(game);
  const counts = repetitionCounts(g);
  const root = new Node();
  const a = await analyse(model, game);
  const expand = (node, moves, win) => {
    node.moves = moves.map((x) => x.m);
    node.P = softmax(moves.map((x) => x.logit));
    node.N = new Array(moves.length).fill(0);
    node.W = new Array(moves.length).fill(0);
    node.kids = new Array(moves.length).fill(null);
    node.value = 2 * win - 1;
  };
  expand(root, a.moves, a.win);
  const select = (node) => {
    const n = node.N.reduce((s, x) => s + x, 0);
    const parentQ = (node.value + node.W.reduce((s, x) => s + x, 0)) / (n + 1);
    let best = 0, bv = -Infinity;
    for (let i = 0; i < node.moves.length; i++) {
      const q = node.N[i] > 0 ? node.W[i] / node.N[i] : parentQ - fpu;
      const u = cpuct * node.P[i] * Math.sqrt(n + 1) / (1 + node.N[i]);
      if (q + u > bv) { bv = q + u; best = i; }
    }
    return best;
  };
  const terminal = (b, depth) => {
    if (b.isCheckmate()) return -1;
    if (b.isStalemate() || b.isInsufficientMaterial() || +b.fen().split(" ")[4] >= 100) return 0;
    if (depth > 0 && (counts.get(posKey(b.fen())) || 0) >= 1) return 0;
    return null;
  };
  const backup = (path, value) => {
    for (let i = path.length - 1; i >= 0; i--) {
      const [node, k] = path[i];
      value = -value;
      node.N[k] += 1;
      node.W[k] += value;
    }
  };
  let done = 1;
  if (root.moves.length > 1) {
    for (; done < sims; done++) {
      if (cancelled && cancelled()) break;
      let node = root, kid = null;
      const path = [];
      const pushed = [];
      for (;;) {
        const k = select(node);
        path.push([node, k]);
        g.move(mv(node.moves[k]));
        const key = posKey(g.fen());
        counts.set(key, (counts.get(key) || 0) + 1);
        pushed.push(key);
        kid = node.kids[k];
        if (kid === null) {
          // The position itself was just counted, so a repeat shows as a count of 2.
          counts.set(key, counts.get(key) - 1);
          const t = terminal(g, path.length);
          counts.set(key, counts.get(key) + 1);
          kid = node.kids[k] = new Node(t);
          if (t === null) {
            const e = encode(g);
            const legal = legalMoves(g, e.flip);
            const [r] = await net.evaluate(model, [e]);
            expand(kid, legal.map((x) => ({ m: x.m, logit: r.policy[x.idx] })), r.win);
            backup(path, kid.value);
          } else backup(path, t);
          break;
        }
        if (kid.terminal !== null) { backup(path, kid.terminal); break; }
        node = kid;
      }
      for (const key of pushed.reverse()) { counts.set(key, counts.get(key) - 1); g.undo(); }
      if (onProgress && (done % 8 === 0)) onProgress(done + 1, root);
    }
  }
  let best = 0;
  root.moves.forEach((_, i) => { if (root.N[i] + 1e-3 * root.P[i] > root.N[best] + 1e-3 * root.P[best]) best = i; });
  const visits = root.moves.map((m, i) => ({ m, n: root.N[i], p: root.P[i], q: root.N[i] ? root.W[i] / root.N[i] : null }))
    .sort((x, y) => y.n - x.n);
  return { move: root.moves[best], analysis: a, visits, sims: done, root };
}

/** Principal variation: follow the most visited move down the tree. -> [chess.js moves] */
export function principalVariation(root, max = 10) {
  const pv = [];
  let node = root;
  while (node && node.moves && node.N && pv.length < max) {
    let best = -1;
    node.N.forEach((n, i) => { if (n > 0 && (best < 0 || n > node.N[best])) best = i; });
    if (best < 0) break;
    pv.push(node.moves[best]);
    node = node.kids[best];
  }
  return pv;
}
