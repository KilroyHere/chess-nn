// Lenses: one board, one panel. Each lens is a way of looking at the current position, drawn on the
// main board and explained in the panel. All of it is computed live by the networks in the browser.
//   best       the model's candidate moves and its win/draw/loss estimate
//   search     128-simulation tree search: visits, main line, and whether search changes the move
//   layers     the move it favours after each layer ("logit lens")
//   attention  where a square looks, per layer and head
//   relations  the exact piece relations that bias attention
//   compare    the 1M and 9M models on the same position
import { ELO, board, state } from "./app.js";
import { encode, legalMoves, MODELS, net, sqIndex, sqName } from "./net.js";
import { analyse, mcts, principalVariation } from "./search.js";
import { store } from "./store.js";
import { Chess } from "./vendor/chess.js";

const $ = (id) => document.getElementById(id);
const pct = (x) => `${Math.round(x * 100)}%`;
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const NAMES = { p: "pawn", n: "knight", b: "bishop", r: "rook", q: "queen", k: "king" };
const LENSES = {
  best: { name: "Best moves", note: "Its candidate moves, from one pass. Arrow thickness is probability." },
  search: { name: "Search", note: "128 simulations of tree search guided by the network. Arrows show where the search spent its time." },
  layers: { name: "Layers", note: "The move it would pick after each layer. The final output head is applied early (a \u201clogit lens\u201d): a window, not a decision." },
  attention: { name: "Attention", note: "Where a square looks. Click any square on the board to look from there." },
  relations: { name: "Relations", note: "The exact piece relations the network is given; they bias its attention. Click any square." },
  compare: { name: "1M vs 9M", note: "Both networks on the same position: 9M in orange, 1M in blue." },
};
const RELS = [
  { id: "att", label: "Attacks or defends", ids: [8], verb: "attacks or defends" },
  { id: "by", label: "Attacked or defended by", ids: [9], verb: "is attacked or defended from" },
  { id: "line", label: "Clear line", ids: [0, 1], verb: "has a clear rank, file or diagonal to" },
  { id: "xo", label: "Through their piece", ids: [3, 5], verb: "sees through exactly one enemy piece (a pin or skewer) to" },
  { id: "xm", label: "Through your piece", ids: [2, 4], verb: "sees through exactly one friendly piece (a discovered attack) to" },
];

const L = { tok: 0, insp: null, srch: null, cmp: null, q: null, layer: -1, head: -1, rel: "att", ideas: true };

const fenNow = () => store.game.fen();
const ctxOk = (x) => x && x.fen === fenNow() && x.model === store.model;

function describe(game, sq) {
  const p = game.get(sq);
  return p ? `the ${p.color === "w" ? "white" : "black"} ${NAMES[p.type]} on ${sq}` : `the empty square ${sq}`;
}
const cap = (s) => s[0].toUpperCase() + s.slice(1);
const argmax = (a) => a.indexOf(Math.max(...a));

/** SAN line with move numbers, from the current position. */
function formatLine(game, moves) {
  const [, turn, , , , full] = game.fen().split(" ");
  let n = +full, white = turn === "w", out = [];
  moves.forEach((m, i) => {
    if (white) out.push(`${n}.\u00a0${m.san}`);
    else out.push(i === 0 ? `${n}\u2026\u00a0${m.san}` : m.san);
    if (!white) n++;
    white = !white;
  });
  return out.join(" ");
}

// ---------- data, fetched per position and lens

async function getInspect() {
  if (ctxOk(L.insp)) return L.insp;
  const my = L.tok, game = new Chess(fenNow()), model = store.model;
  const e = encode(game);
  const legal = legalMoves(game, e.flip);
  if (!legal.length) return null;
  const d = await net.inspect(model, e);
  if (my !== L.tok) return null;
  const sm = (off) => {
    const xs = legal.map((x) => d.layerPolicy[off + x.idx]), m = Math.max(...xs), ex = xs.map((x) => Math.exp(x - m)), s = ex.reduce((a, b) => a + b, 0);
    return ex.map((x) => x / s);
  };
  const lens = Array.from({ length: d.L }, (_, l) => sm(l * 4096));
  const final = argmax(lens[d.L - 1]);
  L.insp = { ...d, game, flip: e.flip, legal, lens, final, fen: game.fen(), model };
  if (L.layer < 0 || L.layer >= d.L) L.layer = d.L - 1;
  if (!L.q) L.q = legal[final].m.from;
  return L.insp;
}

async function runSearch() {
  if (ctxOk(L.srch) || (L.srch && L.srch.running && L.srch.fen === fenNow())) return;
  const my = L.tok, game = new Chess(fenNow()), model = store.model, fen = game.fen();
  // mcts needs the game's history for repetitions: search the live game, read nothing else from it.
  L.srch = { fen, model, running: true, n: 0, root: null };
  render();
  const r = await mcts(model, store.game, {
    sims: 128,
    cancelled: () => my !== L.tok,
    onProgress: (n, root) => { if (my === L.tok) { L.srch.n = n; L.srch.root = root; render(); } },
  });
  if (my !== L.tok) return;
  L.srch = { fen, model, running: false, n: r.sims, root: r.root, r, game };
  render();
}

async function getCompare() {
  if (L.cmp && L.cmp.fen === fenNow()) return L.cmp;
  const my = L.tok, game = new Chess(fenNow());
  const g = store.game; // analyse reads the position only
  const [a9, a1] = [await analyse("n9", g), await analyse("m1", g)];
  if (my !== L.tok) return null;
  L.cmp = { fen: game.fen(), a9, a1 };
  return L.cmp;
}

// ---------- the render loop: board overlay + panel for the active lens

let busy = 0;
async function render() {
  const lens = store.lens, game = store.game, a = store.analysis;
  $("lens-note").textContent = LENSES[lens].note;
  const body = $("lens-body");
  if (game.isGameOver()) { board.renderArrows([]); board.setHeat([]); body.innerHTML = `<p class="empty">The game is over. Start a new one, or take a move back.</p>`; return; }
  try {
    if (lens === "best") return renderBest(a);
    if (lens === "search") return renderSearch();
    if (lens === "compare") {
      board.setHeat([]);
      const my = ++busy;
      if (!(L.cmp && L.cmp.fen === fenNow())) body.innerHTML = `<p class="empty">Running both networks\u2026</p>`;
      const c = await getCompare();
      if (c && my === busy && store.lens === "compare") renderCompare(c);
      return;
    }
    // layers, attention, relations need the network's internals
    const my = ++busy;
    if (!ctxOk(L.insp)) { body.classList.add("dim"); if (!body.firstChild) body.innerHTML = `<p class="empty">Reading the network\u2026</p>`; }
    const d = await getInspect();
    body.classList.remove("dim");
    if (!d || my !== busy || store.lens !== lens) return;
    if (lens === "layers") renderLayers(d);
    else if (lens === "attention") renderAttention(d);
    else renderRelations(d);
  } catch (e) {
    body.innerHTML = `<p class="empty">Could not run the model: ${esc(e.message)}</p>`;
  }
}

function moveArrows(list, cls = "", min = 0.08, max = 5) {
  const top = Math.max(...list.map((x) => x.v), 1e-9);
  return list.filter((x) => x.v / top > min).slice(0, max).map((x) => ({ from: x.m.from, to: x.m.to, w: x.v / top, cls }));
}

function wdlBar(wdl, flip, model) {
  const [w, d, l] = flip ? [wdl[2], wdl[1], wdl[0]] : wdl; // shown from White's side
  if (model === "m1") // the 1M model has no draw output: one expected score
    return `<div class="wdl" aria-hidden="true"><i class="w" style="width:${pct(w)}"></i><i class="b" style="width:${pct(l)}"></i></div>
    <div class="wdl-l"><span>White <b>${pct(w)}</b></span><span>expected score (no draw output)</span><span>Black <b>${pct(l)}</b></span></div>`;
  return `<div class="wdl" aria-hidden="true"><i class="w" style="width:${pct(w)}"></i><i class="d" style="width:${pct(d)}"></i><i class="b" style="width:${pct(l)}"></i></div>
    <div class="wdl-l"><span>White <b>${pct(w)}</b></span><span>Draw <b>${pct(d)}</b></span><span>Black <b>${pct(l)}</b></span></div>`;
}

function rows(list) {
  return `<ol class="rows">${list.map((r, i) => `<li${i ? "" : ' class="first"'}><span class="san">${esc(r.san)}</span><span class="bar"><i style="width:${Math.max(2, r.v * 100)}%"></i></span><span class="num">${esc(r.label)}</span></li>`).join("")}</ol>`;
}

function renderBest(a) {
  board.setHeat([]);
  const body = $("lens-body");
  if (!a || a.fen !== fenNow()) { body.classList.add("dim"); return; }
  body.classList.remove("dim");
  const mine = store.game.turn() === store.human;
  board.renderArrows(L.ideas || !mine ? moveArrows(a.moves.map((x) => ({ m: x.m, v: x.p }))) : []);
  body.innerHTML = wdlBar(a.wdl, a.flip, a.model) + rows(a.moves.slice(0, 5).map((x) => ({ san: x.m.san, v: x.p, label: pct(x.p) }))) +
    `<label class="check"><input type="checkbox" id="ideas"${L.ideas ? " checked" : ""}>Show its ideas on your turn</label>`;
}

function renderSearch() {
  board.setHeat([]);
  const body = $("lens-body"), s = L.srch;
  if (!s || s.fen !== fenNow()) {
    body.innerHTML = `<p class="empty">${store.game.turn() === store.human ? "Starting the search\u2026" : "The search runs on your turn, after the model has moved."}</p>`;
    return;
  }
  const root = s.root;
  if (!root) { body.innerHTML = `<p class="empty">Searching\u2026</p>`; return; }
  const tot = root.N.reduce((x, y) => x + y, 0) || 1;
  const vis = root.moves.map((m, i) => ({ m, n: root.N[i], q: root.N[i] ? root.W[i] / root.N[i] : null })).sort((x, y) => y.n - x.n);
  board.renderArrows(moveArrows(vis.map((v) => ({ m: v.m, v: v.n / tot }))));
  const pv = principalVariation(root, 8);
  const a = store.analysis;
  const one = a && a.fen === fenNow() ? a.moves.reduce((b, x) => (x.logit > b.logit ? x : b)).m.san : null;
  const best = vis[0].m.san;
  const verdict = s.running ? `Searching: ${s.n} of 128` :
    one === null ? "" : one === best ? `Search agrees with the one-pass move, ${esc(best)}.` : `Search changes the move: one pass plays ${esc(one)}, search plays ${esc(best)}.`;
  body.innerHTML = `<p class="verdict${s.running ? " run" : ""}">${verdict}</p>` +
    rows(vis.slice(0, 5).map((v) => ({ san: v.m.san, v: v.n / tot, label: `${v.n} \u00b7 ${v.q === null ? "\u2013" : pct((v.q + 1) / 2)}` }))) +
    `<p class="small">Visits \u00b7 expected score after the move, for the side to move.</p>` +
    (pv.length ? `<p class="line"><b>Main line</b> ${esc(formatLine(store.game, pv))}</p>` : "");
}

function renderLayers(d) {
  const fm = d.legal[d.final].m;
  let first = d.L - 1;
  while (first > 0 && argmax(d.lens[first - 1]) === d.final) first--;
  const top = d.legal[argmax(d.lens[L.layer])].m, pTop = Math.max(...d.lens[L.layer]);
  board.setHeat([]);
  board.renderArrows([{ from: fm.from, to: fm.to, w: 0.5, cls: "ghost" }, { from: top.from, to: top.to, w: 0.9 }]);
  $("lens-body").innerHTML = `<div class="lens-bars" role="group" aria-label="Layers">${d.lens.map((p, l) => {
    const t = argmax(p);
    return `<button class="lc${t === d.final ? " hit" : ""}" data-l="${l}" aria-pressed="${l === L.layer}" aria-label="Layer ${l + 1}: ${esc(d.legal[t].m.san)}"><span class="lb"><i style="height:${Math.max(3, p[d.final] * 100)}%"></i></span><span class="lm">${esc(d.legal[t].m.san)}</span><span class="ln">${l + 1}</span></button>`;
  }).join("")}</div>
    <p class="verdict">Layer ${L.layer + 1} of ${d.L} favours <b>${esc(top.san)}</b> (${pct(pTop)}). ${first === 0 ? `It plays ${esc(fm.san)} from the first layer on.` : `Its final move, ${esc(fm.san)}, takes the lead at layer ${first + 1}.`}</p>
    <p class="small">Bars: the chance it gives its final move, ${esc(fm.san)}, at each depth. Orange: layers where it is already the favourite. Grey arrow: the final move.</p>`;
}

function heatFor(d, view, head) {
  const q = sqIndex(L.q) ^ (d.flip ? 56 : 0), out = new Float32Array(64);
  if (view === "attention") {
    const base = L.layer * d.H * 4096 + q * 64, hs = head < 0 ? [...Array(d.H).keys()] : [head];
    for (const h of hs) for (let j = 0; j < 64; j++) out[j] += d.attn[base + h * 4096 + j] / hs.length;
  } else {
    for (const r of RELS.find((x) => x.id === L.rel).ids) for (let j = 0; j < 64; j++) out[j] = Math.max(out[j], d.rel[r * 4096 + q * 64 + j]);
  }
  return out; // indexed in the model's frame
}
const dSq = (d, j) => sqName(j ^ (d.flip ? 56 : 0));

function renderAttention(d) {
  const v = heatFor(d, "attention", L.head), max = Math.max(...v, 1e-9);
  const ranked = [...v.keys()].sort((x, y) => v[y] - v[x]);
  const top3 = new Set(ranked.slice(0, 3));
  // Weak squares fade out so the few that matter stand out.
  const heat = (x) => { const r = x / max; return r < 0.25 ? 0 : Math.pow((r - 0.25) / 0.75, 1.2) * 0.85; };
  board.setHeat([...v.keys()].map((j) => ({ sq: dSq(d, j), a: heat(v[j]), label: top3.has(j) ? pct(v[j]) : "" })), L.q);
  const fm = d.legal[d.final].m;
  board.renderArrows([{ from: fm.from, to: fm.to, w: 0.5, cls: "ghost" }]);
  const thumbs = [-1, ...Array(d.H).keys()].map((h) => {
    const t = heatFor(d, "attention", h), m = Math.max(...t, 1e-9);
    let g = "";
    for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) {
      const f = board.white ? x : 7 - x, r = board.white ? 7 - y : y, sq = sqName(r * 8 + f);
      const j = sqIndex(sq) ^ (d.flip ? 56 : 0);
      g += `<i style="--a:${Math.max(0, (t[j] / m - 0.25) / 0.75).toFixed(2)}"${sq === L.q ? ' class="q"' : ""}></i>`;
    }
    return `<button class="hd" data-h="${h}" aria-pressed="${h === L.head}"><span class="mini">${g}</span><span>${h < 0 ? "All" : "Head " + (h + 1)}</span></button>`;
  }).join("");
  const where = ranked.slice(0, 3).map((j) => `${dSq(d, j)} (${pct(v[j])})`).join(", ");
  $("lens-body").innerHTML = `<p class="verdict">${cap(describe(d.game, L.q))} looks most at ${where}.</p>
    <label class="slider"><span>Layer ${L.layer + 1} of ${d.L}</span><input type="range" id="ilayer" min="1" max="${d.L}" value="${L.layer + 1}"></label>
    <div class="heads" role="group" aria-label="Attention heads">${thumbs}</div>`;
}

function renderRelations(d) {
  const v = heatFor(d, "relations", -1);
  board.setHeat([...v.keys()].map((j) => ({ sq: dSq(d, j), a: v[j] * 0.75 })), L.q);
  board.renderArrows([]);
  const r = RELS.find((x) => x.id === L.rel);
  const sqs = [...v.keys()].filter((j) => v[j] > 0).map((j) => dSq(d, j));
  const who = describe(d.game, L.q);
  $("lens-body").innerHTML = `<div class="chips" role="group" aria-label="Relation">${RELS.map((x) => `<button data-r="${x.id}" aria-pressed="${x.id === L.rel}">${x.label}</button>`).join("")}</div>
    <p class="verdict">${sqs.length ? `${cap(who)} ${r.verb} ${sqs.join(", ")}.` : `${cap(who)}: nothing for this relation.`}</p>
    <p class="small">These are facts about the board, computed exactly. Each layer turns them into a learned bias on attention, per head.</p>`;
}

function renderCompare(c) {
  const top = (a) => a.moves.reduce((b, x) => (x.logit > b.logit ? x : b)).m;
  const t9 = top(c.a9), t1 = top(c.a1);
  board.renderArrows([...moveArrows(c.a1.moves.map((x) => ({ m: x.m, v: x.p })), "alt", 0.15, 3), ...moveArrows(c.a9.moves.map((x) => ({ m: x.m, v: x.p })), "", 0.15, 3)]);
  const col = (k, a) => `<div class="cmp-col ${k}"><h4>${MODELS[k].label} <span>${MODELS[k].params} parameters \u00b7 ${ELO[k].pass} Elo</span></h4>${wdlBar(a.wdl, a.flip, k)}${rows(a.moves.slice(0, 3).map((x) => ({ san: x.m.san, v: x.p, label: pct(x.p) })))}</div>`;
  $("lens-body").innerHTML = `<p class="verdict">${t9.san === t1.san ? `Both play <b>${esc(t9.san)}</b>.` : `They disagree: 9M plays <b>${esc(t9.san)}</b>, 1M plays <b>${esc(t1.san)}</b>.`}</p><div class="cmp">${col("n9", c.a9)}${col("m1", c.a1)}</div>`;
}

// ---------- events

function setLens(k) {
  store.set("lens", k);
  for (const b of $("lenses").querySelectorAll("button")) b.setAttribute("aria-selected", String(b.dataset.v === k));
  $("lens-body").innerHTML = "";
  if (k === "search" && !state.thinking && store.game.turn() === store.human)
    runSearch().catch((e) => { $("lens-body").innerHTML = `<p class="empty">${esc(e.message)}</p>`; });
  render();
}

$("lenses").innerHTML = Object.entries(LENSES).map(([k, v]) => `<button role="tab" data-v="${k}" aria-selected="${k === store.lens}">${v.name}</button>`).join("");
$("lenses").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) setLens(b.dataset.v); });

$("lens-body").addEventListener("click", (e) => {
  const lc = e.target.closest(".lc"), hd = e.target.closest(".hd"), ch = e.target.closest(".chips button");
  if (lc) { L.layer = +lc.dataset.l; render(); }
  else if (hd) { L.head = +hd.dataset.h; render(); }
  else if (ch) { L.rel = ch.dataset.r; render(); }
});
$("lens-body").addEventListener("input", (e) => { if (e.target.id === "ilayer") { L.layer = +e.target.value - 1; render(); } });
$("lens-body").addEventListener("change", (e) => { if (e.target.id === "ideas") { L.ideas = e.target.checked; render(); } });

store.on("position", () => {
  L.tok++;
  L.q = null;
  L.srch = null;
  board.setHeat([]);
  if (store.lens !== "best") board.renderArrows([]);
});
store.on("analysis", () => {
  // Search waits for your turn, so it never competes with the model's own move.
  if (store.lens === "search" && store.game.turn() === store.human) runSearch().catch(() => {});
  render();
});
store.on("thinking", (on) => { if (on && store.lens === "search") $("lens-body").innerHTML = `<p class="empty">The model is choosing its move\u2026</p>`; });
store.on("search-progress", (root) => {
  // The model's own search (when it plays with search) drawn while it thinks.
  const tot = root.N.reduce((x, y) => x + y, 0) || 1;
  board.renderArrows(moveArrows(root.moves.map((m, i) => ({ m, v: root.N[i] / tot }))));
});
store.on("square", (sq) => {
  if (!["attention", "relations"].includes(store.lens)) return;
  L.q = sq;
  render();
});
store.on("settings", ({ key }) => {
  if (key === "model") { L.tok++; L.insp = null; L.srch = null; renderArch(); }
  if (key === "human") render();
});

// ---------- the network diagram (below the studio)

const ARCH = {
  n9: { d: 256, L: 13, hid: 512, params: "8,661,747", value: "win, draw or loss" },
  m1: { d: 80, L: 14, hid: 160, params: "981,889", value: "win probability" },
};
function renderArch() {
  const a = ARCH[store.model];
  $("arch").innerHTML = [
    ["Board", "64 squares, always seen from the side to move"],
    ["Tokens", `piece, square, castling and en passant embeddings: 64 \u00d7 ${a.d}`],
    [`${a.L} layers`, `8-head attention biased by piece relations, then a SwiGLU MLP (${a.hid} wide)`],
    ["Policy head", "from-square \u00d7 to-square: a score for each of 4,096 moves"],
    ["Value head", a.value],
  ].map(([t, d], i) => `<li${i === 2 ? ' class="stack-l"' : ""}><b>${t}</b><span>${d}</span></li>`).join("");
  $("arch-p").textContent = `${MODELS[store.model].label} model \u00b7 ${a.params} parameters`;
}
renderArch();
setLens(store.lens);
