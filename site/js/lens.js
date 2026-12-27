// The network diagram and its lenses. One board, one panel: the diagram at the top of the panel is the
// network itself (board -> relations -> layers -> policy / value -> search). Each stage shows a live
// preview of the current position; clicking it applies its lens to the board and opens its detail.
// Hovering anything (a move, a square, a layer, a head) lights up its counterpart.
import { ELO, board, loadPosition, setModel, state } from "./app.js";
import { encode, legalMoves, MODELS, net, sqIndex, sqName } from "./net.js";
import { analyse, mcts, principalVariation } from "./search.js";
import { store } from "./store.js";
import { Chess } from "./vendor/chess.js";

const $ = (id) => document.getElementById(id);
const pct = (x) => `${Math.round(x * 100)}%`;
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const NAMES = { p: "pawn", n: "knight", b: "bishop", r: "rook", q: "queen", k: "king" };
const cap = (s) => s[0].toUpperCase() + s.slice(1);
const argmax = (a) => a.indexOf(Math.max(...a));
const delta = (x) => { const n = Math.round(x * 100); return n === 0 ? "\u00b10" : (n > 0 ? "+" : "\u2212") + Math.abs(n); };

const STAGES = {
  input: { name: "Board", sub: "64 tokens", note: "The network reads 64 tokens, one per square: which piece stands there, as yours or theirs, seen from the side to move. Castling rights and en passant are added to every token." },
  relations: { name: "Relations", sub: "what it is told", note: "Exact facts about the board, computed before the network runs: what attacks what, clear lines, pins. They bias attention in every layer. Click any square to look from there." },
  layers: { name: "Layers", sub: "", note: "" },
  policy: { name: "Policy", sub: "its move", note: "The policy head scores every from-square to to-square pair. Arrows: its candidate moves. Hover a piece to see its moves; hover a move to find it on the board." },
  value: { name: "Value", sub: "its verdict", note: "The value head rates the position, and the network rates the position after each of its top moves: how each candidate changes its verdict." },
  search: { name: "Search", sub: "MCTS 128", note: "Tree search uses the policy to choose what to try and the value to judge it, 128 times. Arrows: where the search spent its time." },
  compare: { name: "Compare", sub: "1M vs 9M", note: "Both networks on the same position: 9M in orange, 1M in blue. Hover a move to find it on the board." },
};
const LAYER_NOTE = {
  attention: "Where a square looks, in one layer and head. Click any square to look from there; hover a square for its share.",
  choice: "The move it would play after each layer: the final output head applied early (a \u201clogit lens\u201d), a window rather than a decision. Hover a layer to preview its move.",
};
const RELS = [
  { id: "att", label: "Attacks or defends", ids: [8], verb: "attacks or defends" },
  { id: "by", label: "Attacked or defended by", ids: [9], verb: "is attacked or defended from" },
  { id: "line", label: "Clear line", ids: [0, 1], verb: "has a clear rank, file or diagonal to" },
  { id: "xo", label: "Through their piece", ids: [3, 5], verb: "sees through exactly one enemy piece (a pin or skewer) to" },
  { id: "xm", label: "Through your piece", ids: [2, 4], verb: "sees through exactly one friendly piece (a discovered attack) to" },
];
const REL_NAMES = ["clear rank or file", "clear diagonal", "through your piece (rank/file)", "through their piece (rank/file)", "through your piece (diagonal)", "through their piece (diagonal)", "knight's jump", "king's step", "attacks or defends", "attacked or defended by"];
const ARCH = { n9: { d: 256, L: 13, hid: 512 }, m1: { d: 80, L: 14, hid: 160 } };

const L = { tok: 0, stok: 0, anim: 0, insp: null, srch: null, cmp: null, kids: null, q: null, layer: -1, head: -1, rel: "att", ideas: true, sub: "attention",
  psub: "moves", temp: 1, from: null, illegal: false, sims: 128 };
const PSUB_NOTE = {
  moves: "The policy head scores every from-square to to-square pair; these are its candidate moves. Hover a piece to see its moves, or a move to find it on the board.",
  fromto: "Policy as two steps: which piece it wants to move (heat on its pieces), then where. Click a piece to pick it.",
};

const fenNow = () => store.game.fen();
const ctxOk = (x) => x && x.fen === fenNow() && x.model === store.model;
const describe = (game, sq) => { const p = game.get(sq); return p ? `the ${p.color === "w" ? "white" : "black"} ${NAMES[p.type]} on ${sq}` : `the empty square ${sq}`; };

function formatLine(game, moves) {
  const [, turn, , , , full] = game.fen().split(" ");
  let n = +full, white = turn === "w";
  return moves.map((m, i) => {
    const s = white ? `${n}.\u00a0${m.san}` : i === 0 ? `${n}\u2026\u00a0${m.san}` : m.san;
    if (!white) n++;
    white = !white;
    return s;
  }).join(" ");
}

// ---------- data, fetched per position

async function getInspect() {
  if (ctxOk(L.insp)) return L.insp;
  const my = L.tok, game = new Chess(fenNow()), model = store.model;
  const e = encode(game);
  const legal = legalMoves(game, e.flip);
  if (!legal.length) return null;
  const d = await net.inspect(model, e);
  if (my !== L.tok || model !== store.model) return null;
  const sm = (off) => {
    const xs = legal.map((x) => d.layerPolicy[off + x.idx]), m = Math.max(...xs), ex = xs.map((x) => Math.exp(x - m)), s = ex.reduce((a, b) => a + b, 0);
    return ex.map((x) => x / s);
  };
  const lens = Array.from({ length: d.L }, (_, l) => sm(l * 4096));
  L.insp = { ...d, game, flip: e.flip, aux: e.aux, legal, lens, final: argmax(lens[d.L - 1]), fen: game.fen(), model };
  if (L.layer < 0 || L.layer >= d.L) L.layer = d.L - 1;
  if (!L.q) L.q = legal[L.insp.final].m.from;
  return L.insp;
}

async function getKids(a) {
  if (ctxOk(L.kids)) return L.kids;
  const my = L.tok, model = store.model, g = new Chess(fenNow());
  const top = a.moves.slice(0, 5), encs = [], rows = [];
  for (const x of top) {
    g.move({ from: x.m.from, to: x.m.to, promotion: x.m.promotion });
    if (g.isCheckmate()) rows.push({ m: x.m, p: x.p, after: 1 });
    else if (g.isDraw()) rows.push({ m: x.m, p: x.p, after: 0.5 });
    else { rows.push({ m: x.m, p: x.p, after: null, k: encs.length }); encs.push(encode(g)); }
    g.undo();
  }
  const rs = encs.length ? await net.evaluate(model, encs) : [];
  if (my !== L.tok) return null;
  for (const r of rows) if (r.after === null) r.after = 1 - rs[r.k].win; // the child's value is the opponent's
  L.kids = { fen: fenNow(), model, rows };
  return L.kids;
}

async function runSearch() {
  const same = L.srch && L.srch.fen === fenNow() && L.srch.model === store.model && L.srch.sims === L.sims;
  if (same) return;
  const my = L.tok, st = ++L.stok, model = store.model, fen = fenNow(), sims = L.sims;
  const live = () => my === L.tok && st === L.stok;
  L.srch = { fen, model, sims, running: true, n: 0, root: null };
  render();
  const r = await mcts(model, store.game, {
    sims,
    cancelled: () => !live(),
    onProgress: (n, root) => { if (live()) { L.srch.n = n; L.srch.root = root; render(); } },
  });
  if (!live()) return;
  L.srch = { fen, model, sims, running: false, n: r.sims, root: r.root };
  render();
}

async function getCompare() {
  if (L.cmp && L.cmp.fen === fenNow()) return L.cmp;
  const my = L.tok, fen = fenNow();
  const a9 = await analyse("n9", store.game), a1 = await analyse("m1", store.game);
  if (my !== L.tok) return null;
  L.cmp = { fen, a9, a1 };
  return L.cmp;
}

// ---------- shared pieces

function moveArrows(list, cls = "", min = 0.08, max = 5) {
  const top = Math.max(...list.map((x) => x.v), 1e-9);
  return list.filter((x) => x.v / top > min).slice(0, max).map((x) => ({ from: x.m.from, to: x.m.to, w: x.v / top, cls }));
}

function wdlBar(wdl, flip, model) {
  const [w, d, l] = flip ? [wdl[2], wdl[1], wdl[0]] : wdl; // shown from White's side
  if (model === "m1") // the 1M model has no draw output: one expected score
    return `<div class="wdl" aria-hidden="true"><i class="w" style="width:${pct(w)}"></i><i class="b" style="width:${pct(l)}"></i></div>
    <div class="wdl-l"><span>White <b>${pct(w)}</b></span><span>no draw output</span><span>Black <b>${pct(l)}</b></span></div>`;
  return `<div class="wdl" aria-hidden="true"><i class="w" style="width:${pct(w)}"></i><i class="d" style="width:${pct(d)}"></i><i class="b" style="width:${pct(l)}"></i></div>
    <div class="wdl-l"><span>White <b>${pct(w)}</b></span><span>Draw <b>${pct(d)}</b></span><span>Black <b>${pct(l)}</b></span></div>`;
}

/** Move rows that light up their arrow on hover: [{m, v (0..1 bar), label}] */
function rows(list, cls = "") {
  return `<ol class="rows ${cls}">${list.map((r, i) => `<li${i ? "" : ' class="first"'} data-f="${r.m.from}" data-t="${r.m.to}" tabindex="0"><span class="san">${esc(r.m.san)}</span><span class="bar"><i style="width:${Math.max(2, r.v * 100)}%"></i></span><span class="num">${esc(r.label)}</span></li>`).join("")}</ol>`;
}

const dSq = (d, j) => sqName(j ^ (d.flip ? 56 : 0)); // model frame -> board square
const mIdx = (d, sq) => sqIndex(sq) ^ (d.flip ? 56 : 0);

function attnRow(d, layer, head) {
  const q = mIdx(d, L.q), out = new Float32Array(64), base = layer * d.H * 4096 + q * 64;
  const hs = head < 0 ? [...Array(d.H).keys()] : [head];
  for (const h of hs) for (let j = 0; j < 64; j++) out[j] += d.attn[base + h * 4096 + j] / hs.length;
  return out;
}
function relRow(d, ids) {
  const q = mIdx(d, L.q), out = new Float32Array(64);
  for (const r of ids) for (let j = 0; j < 64; j++) out[j] = Math.max(out[j], d.rel[r * 4096 + q * 64 + j]);
  return out;
}

// ---------- the diagram

function renderDiagram() {
  const a = store.analysis && store.analysis.fen === fenNow() ? store.analysis : null;
  const d = ctxOk(L.insp) ? L.insp : null;
  const lens = store.lens, arch = ARCH[store.model];
  const cells = [];
  for (let r = 7; r >= 0; r--) for (let f = 0; f < 8; f++) {
    const p = store.game.get(sqName(r * 8 + f));
    cells.push(p ? (p.color === store.game.turn() ? "me" : "th") : (r + f) % 2 ? "l" : "d");
  }
  let att = null;
  if (d) { att = 0; for (let k = 0; k < 4096; k++) att += d.rel[8 * 4096 + k]; }
  const spark = d ? d.lens.map((p) => `<i style="height:${Math.max(8, p[d.final] * 100)}%"${argmax(p) === d.final ? ' class="hit"' : ""}></i>`).join("") : "";
  const top = a ? a.moves[0] : null;
  const w = a ? (a.flip ? 1 - a.win : a.win) : null;
  const sr = L.srch && L.srch.fen === fenNow() && L.srch.root ? L.srch : null;
  const sBest = sr ? sr.root.moves[argmax(sr.root.N)].san : null;
  const node = (k, inner, extra = "") => `<button class="node${extra}" data-k="${k}" aria-pressed="${lens === k}"><span class="nt">${STAGES[k].name}</span>${inner}</button>`;
  $("diagram").innerHTML =
    node("input", `<span class="mb">${cells.map((c) => `<i class="${c}"></i>`).join("")}</span><span class="ns">64 tokens</span>`) +
    node("relations", `<span class="nv">${att === null ? "\u2013" : att}</span><span class="ns">attack links</span>`) +
    node("layers", `<span class="spark">${spark}</span><span class="ns">${arch.L} \u00d7 ${arch.d}</span>`, " stack") +
    `<span class="fork">` +
    node("policy", `<span class="nv">${top ? esc(top.m.san) : "\u2013"}</span><span class="ns">${top ? pct(top.p) : "its move"}</span>`) +
    node("value", `<span class="vb"><i style="width:${w === null ? 50 : w * 100}%"></i></span><span class="ns">${w === null ? "verdict" : `White ${pct(w)}`}</span>`) +
    `</span>` +
    node("search", `<span class="nv">${sBest ? esc(sBest) : "\u25b8"}</span><span class="ns">${sr ? (L.srch.running ? `${L.srch.n}/${L.srch.sims}` : `${L.srch.sims} sim${L.srch.sims > 1 ? "s" : ""}`) : "run it"}</span>`) +
    node("compare", `<span class="nv"><b class="o">9M</b> <b class="b">1M</b></span><span class="ns">side by side</span>`, " side");
}

// ---------- the active lens: board overlay + detail

let busy = 0;
async function render() {
  renderDiagram();
  const lens = store.lens, game = store.game;
  const sub = lens === "search" ? `MCTS ${L.sims}` : STAGES[lens].sub;
  $("lens-title").textContent = lens === "layers" ? "Layers" : `${STAGES[lens].name} \u00b7 ${sub}`;
  $("lens-note").textContent = lens === "layers" ? LAYER_NOTE[L.sub] : lens === "policy" ? PSUB_NOTE[L.psub] : STAGES[lens].note;
  const body = $("lens-body");
  if (game.isGameOver()) { board.renderArrows([]); board.setHeat([]); body.innerHTML = `<p class="empty">The game is over. Start a new one, or take a move back.</p>`; return; }
  const my = ++busy;
  try {
    if (lens === "policy") return renderPolicy();
    if (lens === "search") return renderSearch();
    if (lens === "value") {
      board.setHeat([]);
      const a = store.analysis;
      if (!a || a.fen !== fenNow()) { body.classList.add("dim"); return; }
      const k = await getKids(a);
      body.classList.remove("dim");
      if (k && my === busy && store.lens === "value") renderValue(a, k);
      return;
    }
    if (lens === "compare") {
      board.setHeat([]);
      if (!(L.cmp && L.cmp.fen === fenNow())) body.innerHTML = `<p class="empty">Running both networks\u2026</p>`;
      const c = await getCompare();
      if (c && my === busy && store.lens === "compare") renderCompare(c);
      return;
    }
    if (!ctxOk(L.insp)) { body.classList.add("dim"); if (!body.firstChild) body.innerHTML = `<p class="empty">Reading the network\u2026</p>`; }
    const d = await getInspect();
    body.classList.remove("dim");
    if (!d || my !== busy || store.lens !== lens) return;
    renderDiagram();
    if (lens === "input") renderInput(d);
    else if (lens === "relations") renderRelations(d);
    else if (L.sub === "attention") renderAttention(d);
    else renderChoice(d);
  } catch (e) {
    body.innerHTML = `<p class="empty">Could not run the model: ${esc(e.message)}</p>`;
  }
}

function policyTabs() {
  return `<div class="seg sub" id="psub" role="group" aria-label="Policy view"><button data-s="moves" aria-pressed="${L.psub === "moves"}">Candidate moves</button><button data-s="fromto" aria-pressed="${L.psub === "fromto"}">From \u2192 to</button></div>`;
}

/** The legal moves' probabilities at temperature T (the model plays the top one whatever T is). */
function tempered(a, T) {
  const ls = a.moves.map((x) => x.logit / T), m = Math.max(...ls), ex = ls.map((x) => Math.exp(x - m)), s = ex.reduce((x, y) => x + y, 0);
  return a.moves.map((x, i) => ({ m: x.m, v: ex[i] / s }));
}

/** Probability mass per from-square (legal moves only). */
function fromMass(a) {
  const mass = {};
  for (const x of a.moves) mass[x.m.from] = (mass[x.m.from] || 0) + x.p;
  return mass;
}

/** Where the piece on L.from would go: legal moves (share of that piece's mass), or all 64 raw scores. */
function toRow(a) {
  const f = sqIndex(L.from) ^ (a.flip ? 56 : 0);
  if (L.illegal) {
    const xs = Array.from({ length: 64 }, (_, t) => a.policy[f * 64 + t]), m = Math.max(...xs), ex = xs.map((x) => Math.exp(x - m)), s = ex.reduce((x, y) => x + y, 0);
    const legalTo = new Set(a.moves.filter((x) => x.m.from === L.from).map((x) => x.m.to));
    const cells = ex.map((x, t) => ({ sq: sqName(t ^ (a.flip ? 56 : 0)), v: x / s }));
    return { cells, legalShare: cells.filter((c) => legalTo.has(c.sq)).reduce((x, c) => x + c.v, 0), legalTo };
  }
  const ms = a.moves.filter((x) => x.m.from === L.from), tot = ms.reduce((x, y) => x + y.p, 0) || 1;
  return { cells: ms.map((x) => ({ sq: x.m.to, v: x.p / tot, m: x.m })), legalTo: new Set(ms.map((x) => x.m.to)) };
}

function renderPolicy() {
  board.setHeat([]);
  const body = $("lens-body"), a = store.analysis;
  if (!a || a.fen !== fenNow()) { body.classList.add("dim"); return; }
  body.classList.remove("dim");
  if (L.psub === "fromto") return renderFromTo(a);
  const mine = store.game.turn() === store.human;
  const ps = tempered(a, L.temp);
  board.renderArrows(L.ideas || !mine ? moveArrows(ps) : []);
  const T = L.temp;
  body.innerHTML = policyTabs() + rows(ps.slice(0, 6).map((x) => ({ m: x.m, v: x.v, label: pct(x.v) }))) +
    `<label class="slider"><span>Temperature <b>${T.toFixed(1)}</b>${T === 1 ? " (as trained)" : T < 1 ? ": sharper, as if more sure" : ": flatter, as if less sure"}</span><input type="range" id="ptemp" min="0.2" max="3" step="0.1" value="${T}"></label>
    <p class="small">Temperature rescales its scores before they become probabilities. It plays its top move either way.</p>
    <label class="check"><input type="checkbox" id="ideas"${L.ideas ? " checked" : ""}>Show its ideas on your turn</label>`;
}

function renderFromTo(a) {
  const mass = fromMass(a);
  const fromSqs = Object.keys(mass).sort((x, y) => mass[y] - mass[x]);
  if (L.from && !mass[L.from] && !L.illegal) L.from = null;
  let verdict;
  if (!L.from) {
    board.setHeat(fromSqs.map((sq) => ({ sq, a: Math.min(0.85, 0.15 + mass[sq] * 0.9), label: mass[sq] >= 0.03 ? pct(mass[sq]) : "" })));
    board.renderArrows([]);
    verdict = `It wants to move ${fromSqs.slice(0, 3).map((sq) => `${describe(store.game, sq).replace(/^the /, "the ")} (${pct(mass[sq])})`).join(", ")}. Click a piece to see where.`;
  } else {
    const r = toRow(a);
    const max = Math.max(...r.cells.map((c) => c.v), 1e-9);
    const top = [...r.cells].sort((x, y) => y.v - x.v);
    const lab = new Set(top.slice(0, 3).map((c) => c.sq));
    board.setHeat(r.cells.map((c) => ({ sq: c.sq, a: Math.pow(c.v / max, 0.7) * 0.8, label: lab.has(c.sq) && c.v >= 0.01 ? pct(c.v) : "" })), L.from);
    const best = a.moves.find((x) => x.m.from === L.from);
    board.renderArrows(best ? [{ from: best.m.from, to: best.m.to, w: 0.7 }] : []);
    const who = describe(store.game, L.from);
    if (L.illegal) verdict = `Over all 64 squares, ${pct(r.legalShare)} of the raw scores for ${who} fall on its ${r.legalTo.size} legal move${r.legalTo.size === 1 ? "" : "s"}. Illegal moves were masked out in training, so these scores were never trained directly.`;
    else verdict = `If it moves ${who} (${pct(mass[L.from] || 0)} of its choice): ${top.slice(0, 3).map((c) => `${c.m.san} ${pct(c.v)}`).join(", ")}.`;
  }
  $("lens-body").innerHTML = policyTabs() + `<p class="verdict">${verdict}</p>
    <label class="check"><input type="checkbox" id="pill"${L.illegal ? " checked" : ""}>Include illegal squares (the raw scores for all 64)</label>
    ${L.from ? `<button class="btn" id="pclear" style="justify-self:start;flex:none">Back to all pieces</button>` : ""}`;
}

function renderValue(a, k) {
  board.renderArrows(moveArrows(k.rows.map((r) => ({ m: r.m, v: r.p }))));
  const side = a.flip ? "Black" : "White";
  const best = k.rows.reduce((b, r) => (r.after > b.after ? r : b));
  $("lens-body").innerHTML = wdlBar(a.wdl, a.flip, a.model) +
    `<p class="verdict">${side} to move scores ${pct(a.win)} now. By value alone, its best follow-up is <b>${esc(best.m.san)}</b> (${pct(best.after)}).</p>` +
    rows(k.rows.map((r) => ({ m: r.m, v: r.after, label: `${pct(r.after)} (${delta(r.after - a.win)})` }))) +
    `<p class="small">${side}'s expected score after each of its top 5 moves, and the change from now: the network's verdict on the position after the move, for the other side, flipped. This is what the lookahead mode uses.</p>`;
}

function simsKnob() {
  return `<div class="seg sub" id="ssims" role="group" aria-label="Simulations">${[1, 8, 32, 128, 512].map((n) => `<button data-n="${n}" aria-pressed="${n === L.sims}">${n}</button>`).join("")}</div>
    <p class="small">Simulations per move. 1 is a single pass of the network; it plays at 2912 Elo with 128. Larger runs take longer on slow devices.</p>`;
}

function renderSearch() {
  board.setHeat([]);
  const body = $("lens-body"), s = L.srch;
  if (!s || s.fen !== fenNow()) {
    body.innerHTML = simsKnob() + `<p class="empty">${store.game.turn() === store.human ? "Starting the search\u2026" : "The search runs on your turn, after the model has moved."}</p>`;
    return;
  }
  const root = s.root;
  if (!root) { body.innerHTML = simsKnob() + `<p class="empty">Searching\u2026</p>`; return; }
  const visits = root.N.reduce((x, y) => x + y, 0);
  // With 1 simulation nothing below the root is visited: show the network's prior instead.
  const tot = visits || 1;
  const vis = root.moves.map((m, i) => ({ m, n: root.N[i], p: root.P[i], q: root.N[i] ? root.W[i] / root.N[i] : null }))
    .sort((x, y) => (visits ? y.n - x.n : y.p - x.p));
  const share = (v) => (visits ? v.n / tot : v.p);
  board.renderArrows(moveArrows(vis.map((v) => ({ m: v.m, v: share(v) }))));
  const pv = principalVariation(root, 8);
  const a = store.analysis;
  const one = a && a.fen === fenNow() ? a.moves[0].m.san : null;
  const best = vis[0].m.san;
  const verdict = s.running ? `Searching: ${s.n} of ${s.sims}` :
    one === null ? "" : one === best ? `With ${s.sims} simulation${s.sims > 1 ? "s" : ""}, search agrees with the one-pass move, ${esc(best)}.` : `With ${s.sims} simulations, search changes the move: one pass plays ${esc(one)}, search plays ${esc(best)}.`;
  body.innerHTML = simsKnob() + `<p class="verdict${s.running ? " run" : ""}">${verdict}</p>` +
    rows(vis.slice(0, 5).map((v) => ({ m: v.m, v: share(v), label: visits ? `${v.n} \u00b7 ${v.q === null ? "\u2013" : pct((v.q + 1) / 2)}` : `prior ${pct(v.p)}` }))) +
    `<p class="small">${visits ? "Visits \u00b7 expected score after the move, for the side to move." : "One simulation evaluates only the current position: the move comes straight from the policy."}</p>` +
    (pv.length ? `<p class="line"><b>Main line</b> ${esc(formatLine(store.game, pv))}</p>` : "");
}

function renderInput(d) {
  board.renderArrows([]);
  const heat = [];
  for (let j = 0; j < 64; j++) {
    const p = d.game.get(dSq(d, j));
    if (p) heat.push({ sq: dSq(d, j), a: 0, label: p.color === d.game.turn() ? "mine" : "theirs" });
  }
  board.setHeat(heat);
  const [c, ep] = d.aux;
  const cast = ["your short", "your long", "their short", "their long"].filter((_, i) => c & (1 << i));
  $("lens-body").innerHTML = `<p class="verdict">${d.flip ? "Black is to move, so the network sees the board mirrored: it always plays up the board, as \u201cmine\u201d against \u201ctheirs\u201d." : "White is to move, so the network sees the board as it stands, with White as \u201cmine\u201d."}</p>
    <ul class="facts"><li><b>${d.legal.length}</b> legal moves</li><li><b>${heat.length}</b> pieces; each square is one of 13 tokens (6 pieces \u00d7 mine or theirs, or empty)</li><li>Castling: <b>${cast.length ? cast.join(", ") : "none"}</b></li><li>En passant: <b>${ep ? "file " + "abcdefgh"[ep - 1] : "none"}</b></li></ul>
    <p class="small">Hover a square to see its token. Each token becomes a learned vector of ${ARCH[store.model].d} numbers: piece + square + castling + en passant.</p>`;
}

function renderRelations(d) {
  const r = RELS.find((x) => x.id === L.rel);
  const v = relRow(d, r.ids);
  board.setHeat([...v.keys()].map((j) => ({ sq: dSq(d, j), a: v[j] * 0.75 })), L.q);
  board.renderArrows([]);
  const sqs = [...v.keys()].filter((j) => v[j] > 0).map((j) => dSq(d, j));
  const who = describe(d.game, L.q);
  $("lens-body").innerHTML = `<div class="chips" role="group" aria-label="Relation">${RELS.map((x) => `<button data-r="${x.id}" aria-pressed="${x.id === L.rel}">${x.label}</button>`).join("")}</div>
    <p class="verdict">${sqs.length ? `${cap(who)} ${r.verb} ${sqs.join(", ")}.` : `${cap(who)}: nothing for this relation.`}</p>
    <p class="small">Hover any square for every relation it has with ${L.q}. Each layer turns these facts into a learned bias on attention, per head.</p>`;
}

function layerTabs() {
  return `<div class="seg sub" id="lsub" role="group" aria-label="Layer view"><button data-s="attention" aria-pressed="${L.sub === "attention"}">Where it looks</button><button data-s="choice" aria-pressed="${L.sub === "choice"}">How the choice forms</button></div>`;
}

function attnOverlay(d, layer, head) {
  const v = attnRow(d, layer, head), max = Math.max(...v, 1e-9);
  const ranked = [...v.keys()].sort((x, y) => v[y] - v[x]);
  const top3 = new Set(ranked.slice(0, 3));
  const heat = (x) => { const r = x / max; return r < 0.25 ? 0 : Math.pow((r - 0.25) / 0.75, 1.2) * 0.85; };
  board.setHeat([...v.keys()].map((j) => ({ sq: dSq(d, j), a: heat(v[j]), label: top3.has(j) ? pct(v[j]) : "" })), L.q);
  return { v, ranked };
}

function renderAttention(d) {
  const { v, ranked } = attnOverlay(d, L.layer, L.head);
  const fm = d.legal[d.final].m;
  board.renderArrows([{ from: fm.from, to: fm.to, w: 0.5, cls: "ghost" }]);
  const thumbs = [-1, ...Array(d.H).keys()].map((h) => {
    const t = attnRow(d, L.layer, h), m = Math.max(...t, 1e-9);
    let g = "";
    for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) {
      const f = board.white ? x : 7 - x, r = board.white ? 7 - y : y, sq = sqName(r * 8 + f);
      g += `<i style="--a:${Math.max(0, (t[mIdx(d, sq)] / m - 0.25) / 0.75).toFixed(2)}"${sq === L.q ? ' class="q"' : ""}></i>`;
    }
    return `<button class="hd" data-h="${h}" aria-pressed="${h === L.head}"><span class="mini">${g}</span><span>${h < 0 ? "All" : "Head " + (h + 1)}</span></button>`;
  }).join("");
  const where = ranked.slice(0, 3).map((j) => `${dSq(d, j)} (${pct(v[j])})`).join(", ");
  $("lens-body").innerHTML = layerTabs() + `<p class="verdict">${cap(describe(d.game, L.q))} looks most at ${where}.</p>
    <label class="slider"><span>Layer ${L.layer + 1} of ${d.L}</span><input type="range" id="ilayer" min="1" max="${d.L}" value="${L.layer + 1}"></label>
    <div class="heads" role="group" aria-label="Attention heads">${thumbs}</div>`;
}

const choiceText = (d, l, top, pTop, fm, first) => `Layer ${l + 1} of ${d.L} favours <b>${esc(top.san)}</b> (${pct(pTop)}). ${first === 0 ? `It plays ${esc(fm.san)} from the first layer on.` : `It settles on its final move, ${esc(fm.san)}, from layer ${first + 1} on.`}`;

function renderChoice(d, preview = null) {
  const fm = d.legal[d.final].m;
  let first = d.L - 1;
  while (first > 0 && argmax(d.lens[first - 1]) === d.final) first--;
  const l = preview ?? L.layer;
  const top = d.legal[argmax(d.lens[l])].m, pTop = Math.max(...d.lens[l]);
  board.setHeat([]);
  board.renderArrows([{ from: fm.from, to: fm.to, w: 0.5, cls: "ghost" }, { from: top.from, to: top.to, w: 0.9 }]);
  if (preview !== null) { const v = $("lverdict"); if (v) v.innerHTML = choiceText(d, l, top, pTop, fm, first); return; }
  $("lens-body").innerHTML = layerTabs() + `<div class="lens-bars" role="group" aria-label="Layers">${d.lens.map((p, k) => {
    const t = argmax(p);
    return `<button class="lc${t === d.final ? " hit" : ""}" data-l="${k}" aria-pressed="${k === L.layer}" aria-label="Layer ${k + 1}: ${esc(d.legal[t].m.san)}"><span class="lb"><i style="height:${Math.max(3, p[d.final] * 100)}%"></i></span><span class="lm">${esc(d.legal[t].m.san)}</span><span class="ln">${k + 1}</span></button>`;
  }).join("")}</div>
    <button class="btn" id="lplay" style="justify-self:start;flex:none">\u25b6 Play through the layers</button>
    <p class="verdict" id="lverdict">${choiceText(d, l, top, pTop, fm, first)}</p>
    <p class="small">Bars: the chance it gives its final move, ${esc(fm.san)}, at each depth. Orange: layers where it is already the favourite. Dark arrow: the final move.</p>`;
}

async function playLayers(d) {
  const my = ++L.anim, tok = L.tok;
  for (let l = 0; l < d.L; l++) {
    if (my !== L.anim || tok !== L.tok || store.lens !== "layers" || L.sub !== "choice") return;
    L.layer = l;
    for (const b of document.querySelectorAll(".lc")) b.setAttribute("aria-pressed", String(+b.dataset.l === l));
    renderChoice(d, l);
    await new Promise((r) => setTimeout(r, 420));
  }
}

function renderCompare(c) {
  const t9 = c.a9.moves[0].m, t1 = c.a1.moves[0].m;
  board.renderArrows([...moveArrows(c.a1.moves.map((x) => ({ m: x.m, v: x.p })), "alt", 0.15, 3), ...moveArrows(c.a9.moves.map((x) => ({ m: x.m, v: x.p })), "", 0.15, 3)]);
  const col = (k, a) => `<div class="cmp-col ${k}"><h4>${MODELS[k].label} <span>${MODELS[k].params} parameters \u00b7 ${ELO[k].pass} Elo</span></h4>${wdlBar(a.wdl, a.flip, k)}${rows(a.moves.slice(0, 3).map((x) => ({ m: x.m, v: x.p, label: pct(x.p) })))}</div>`;
  $("lens-body").innerHTML = `<p class="verdict">${t9.san === t1.san ? `Both play <b>${esc(t9.san)}</b>.` : `They disagree: 9M plays <b>${esc(t9.san)}</b>, 1M plays <b>${esc(t1.san)}</b>.`}</p><div class="cmp">${col("n9", c.a9)}${col("m1", c.a1)}</div>`;
}

// ---------- linked highlighting: hover a square on the board

function hoverSquare(sq) {
  board.tip(null);
  const lens = store.lens;
  if (lens === "policy" && L.psub === "fromto") {
    const a = store.analysis;
    if (!sq || !a || a.fen !== fenNow()) return;
    if (!L.from) { const m = fromMass(a)[sq]; if (m) board.tip(sq, `${pct(m)} of its choice moves this piece`); return; }
    const c = toRow(a).cells.find((x) => x.sq === sq);
    if (c) board.tip(sq, L.illegal ? `${pct(c.v)} of ${L.from}'s scores${toRow(a).legalTo.has(sq) ? "" : " (illegal)"}` : `${c.m.san}: ${pct(c.v)} of this piece's moves`);
    return;
  }
  if (lens === "policy") {
    const a = store.analysis;
    const ms = sq && a && a.fen === fenNow() ? a.moves.filter((x) => x.m.from === sq) : [];
    if (!ms.length) { board.emphasize(null); return; }
    board.emphasize(ms[0].m.from, ms[0].m.to);
    board.tip(sq, ms.slice(0, 4).map((x) => `${x.m.san} ${pct(x.p)}`).join(" \u00b7 "));
    return;
  }
  const d = ctxOk(L.insp) ? L.insp : null;
  if (!sq || !d) return;
  const j = mIdx(d, sq);
  if (lens === "input") {
    const p = d.game.get(sq);
    board.tip(sq, p ? `${p.color === d.game.turn() ? "mine" : "theirs"}: ${NAMES[p.type]}` : "empty square");
  } else if (lens === "relations") {
    const q = mIdx(d, L.q), names = REL_NAMES.filter((_, r) => d.rel[r * 4096 + q * 64 + j]);
    board.tip(sq, sq === L.q ? "the square it looks from" : `${L.q} \u2192 ${sq}: ${names.length ? names.join(", ") : "no relation"}`);
  } else if (lens === "layers" && L.sub === "attention") {
    board.tip(sq, `${pct(attnRow(d, L.layer, L.head)[j])} of ${L.q}'s attention`);
  }
}

// ---------- events

function setLens(k) {
  store.set("lens", k);
  board.emphasize(null);
  board.tip(null);
  $("lens-body").innerHTML = "";
  if (k === "search" && !state.thinking && store.game.turn() === store.human)
    runSearch().catch((e) => { $("lens-body").innerHTML = `<p class="empty">${esc(e.message)}</p>`; });
  render();
}

$("diagram").addEventListener("click", (e) => { const b = e.target.closest(".node"); if (b) setLens(b.dataset.k); });

const body = $("lens-body");
body.addEventListener("click", (e) => {
  const lc = e.target.closest(".lc"), hd = e.target.closest(".hd"), ch = e.target.closest(".chips button"), sb = e.target.closest("#lsub button");
  const ps = e.target.closest("#psub button"), sn = e.target.closest("#ssims button");
  if (ps) { L.psub = ps.dataset.s; L.from = null; render(); return; }
  if (sn) { L.sims = +sn.dataset.n; L.srch = null; if (!state.thinking && store.game.turn() === store.human) runSearch().catch(() => {}); render(); return; }
  if (e.target.closest("#pclear")) { L.from = null; render(); return; }
  if (e.target.closest("#lplay")) { const d = ctxOk(L.insp) ? L.insp : null; if (d) playLayers(d); return; }
  if (lc) { L.anim++; L.layer = +lc.dataset.l; render(); }
  else if (hd) { L.head = +hd.dataset.h; render(); }
  else if (ch) { L.rel = ch.dataset.r; render(); }
  else if (sb) { L.sub = sb.dataset.s; render(); }
});
body.addEventListener("input", (e) => {
  if (e.target.id === "ilayer") { L.layer = +e.target.value - 1; render(); }
  if (e.target.id === "ptemp") {
    // Update the arrows, bars and label in place, so the slider keeps its grip while dragged.
    L.temp = +e.target.value;
    const a = store.analysis;
    if (!a || a.fen !== fenNow()) return;
    const ps = tempered(a, L.temp);
    const mine = store.game.turn() === store.human;
    board.renderArrows(L.ideas || !mine ? moveArrows(ps) : []);
    const byMove = new Map(ps.map((x) => [x.m.from + x.m.to, x.v]));
    for (const li of body.querySelectorAll(".rows li")) {
      const v = byMove.get(li.dataset.f + li.dataset.t) || 0;
      li.querySelector(".bar i").style.width = `${Math.max(2, v * 100)}%`;
      li.querySelector(".num").textContent = pct(v);
    }
    const T = L.temp;
    e.target.previousElementSibling.innerHTML = `Temperature <b>${T.toFixed(1)}</b>${T === 1 ? " (as trained)" : T < 1 ? ": sharper, as if more sure" : ": flatter, as if less sure"}`;
  }
});
body.addEventListener("change", (e) => {
  if (e.target.id === "ideas") { L.ideas = e.target.checked; render(); }
  if (e.target.id === "pill") { L.illegal = e.target.checked; render(); }
});

// Hovering a move row lights up its arrow; a layer bar previews its move; a head previews its heat.
function hoverIn(e) {
  const row = e.target.closest(".rows li"), lc = e.target.closest(".lc"), hd = e.target.closest(".hd");
  const d = ctxOk(L.insp) ? L.insp : null;
  if (row) board.emphasize(row.dataset.f, row.dataset.t);
  else if (lc && d && store.lens === "layers") renderChoice(d, +lc.dataset.l);
  else if (hd && d && store.lens === "layers") attnOverlay(d, L.layer, +hd.dataset.h);
}
function hoverOut(e) {
  const row = e.target.closest(".rows li"), lc = e.target.closest(".lc"), hd = e.target.closest(".hd");
  const d = ctxOk(L.insp) ? L.insp : null;
  if (row) board.emphasize(null);
  else if (lc && d && store.lens === "layers") renderChoice(d, L.layer);
  else if (hd && d && store.lens === "layers") attnOverlay(d, L.layer, L.head);
}
body.addEventListener("pointerover", hoverIn);
body.addEventListener("pointerout", hoverOut);
body.addEventListener("focusin", hoverIn);
body.addEventListener("focusout", hoverOut);

store.on("hover", hoverSquare);
store.on("position", () => {
  L.tok++;
  L.q = null;
  L.srch = null;
  L.kids = null;
  L.from = null;
  L.anim++;
  board.emphasize(null);
  board.tip(null);
  board.setHeat([]);
  if (store.lens !== "policy") board.renderArrows([]);
  renderDiagram();
});
store.on("analysis", () => {
  // Search waits for your turn, so it never competes with the model's own move.
  if (store.lens === "search" && store.game.turn() === store.human) runSearch().catch(() => {});
  render();
  // The diagram's layer and relation previews need the network's internals: fetch them once per position.
  if (store.analysis) getInspect().then(() => renderDiagram()).catch(() => {});
});
store.on("thinking", (on) => { if (on && store.lens === "search") $("lens-body").innerHTML = `<p class="empty">The model is choosing its move\u2026</p>`; });
store.on("search-progress", (root) => {
  const tot = root.N.reduce((x, y) => x + y, 0) || 1;
  board.renderArrows(moveArrows(root.moves.map((m, i) => ({ m, v: root.N[i] / tot }))));
});
store.on("square", (sq) => {
  if (store.lens === "policy" && L.psub === "fromto") {
    const a = store.analysis;
    if (a && a.fen === fenNow() && (a.moves.some((x) => x.m.from === sq) || L.illegal)) { L.from = sq; render(); }
    return;
  }
  if (!(store.lens === "relations" || (store.lens === "layers" && L.sub === "attention"))) return;
  L.q = sq;
  render();
});
store.on("settings", ({ key }) => {
  if (key === "model") { L.tok++; L.insp = null; L.srch = null; L.kids = null; L.layer = -1; renderArch(); renderDiagram(); }
  if (key === "human") render();
});

// ---------- the network section below the studio

function renderArch() {
  const a = ARCH[store.model];
  $("arch").innerHTML = [
    ["Board", "64 squares, always seen from the side to move"],
    ["Tokens", `piece, square, castling and en passant embeddings: 64 \u00d7 ${a.d}`],
    [`${a.L} layers`, `8-head attention biased by piece relations, then a SwiGLU MLP (${a.hid} wide)`],
    ["Policy head", "from-square \u00d7 to-square: a score for each of 4,096 moves"],
    ["Value head", store.model === "m1" ? "win probability" : "win, draw or loss"],
  ].map(([t, d], i) => `<li${i === 2 ? ' class="stack-l"' : ""}><b>${t}</b><span>${d}</span></li>`).join("");
  $("arch-p").textContent = `${MODELS[store.model].label} model \u00b7 ${MODELS[store.model].params} parameters`;
}
renderArch();
setLens("policy");

/** Set up a position and a lens from code (the guided tour, tour.js): always on the 9M model.
 *  opts: fen, note, lens, and optionally sub ("attention" | "choice"), layer and head (0-based), q (square),
 *  rel (a RELS id), psub, sims. */
export function showMe(o) {
  setModel("n9");
  loadPosition(o.fen, o.note || "");
  if (o.sub) L.sub = o.sub;
  if (o.psub) L.psub = o.psub;
  if (o.layer != null) L.layer = o.layer;
  if (o.head != null) L.head = o.head;
  if (o.q) L.q = o.q;
  if (o.rel) L.rel = o.rel;
  if (o.sims) L.sims = o.sims;
  setLens(o.lens);
}
