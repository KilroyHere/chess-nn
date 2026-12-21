// "Inside one move": the network's internals for the shared position, computed live.
//   lens      the policy head applied after every layer: which move it would play at that depth
//   attention where a square looks, per layer and head (click a square on the board)
//   relations the exact piece relations that bias attention (pt/relations.py)
//   diagram   the architecture with the selected model's sizes
import { Board } from "./board.js";
import { encode, legalMoves, net, sqIndex, sqName } from "./net.js";
import { store } from "./store.js";
import { Chess } from "./vendor/chess.js";

const $ = (id) => document.getElementById(id);
const NAMES = { p: "pawn", n: "knight", b: "bishop", r: "rook", q: "queen", k: "king" };
const RELS = [
  { id: "att", label: "Attacks or defends", ids: [8], verb: "attacks or defends" },
  { id: "by", label: "Attacked or defended by", ids: [9], verb: "is attacked or defended by the pieces on" },
  { id: "line", label: "Clear line", ids: [0, 1], verb: "has a clear rank, file or diagonal to" },
  { id: "xo", label: "Through their piece", ids: [3, 5], verb: "sees, through exactly one enemy piece (pins and skewers),", },
  { id: "xm", label: "Through your piece", ids: [2, 4], verb: "sees, through exactly one friendly piece (discovered attacks),", },
];
const ARCH = {
  n9: { d: 256, L: 13, hid: 512, params: "8,661,747", value: "win, draw or loss" },
  m1: { d: 80, L: 14, hid: 160, params: "981,889", value: "win probability" },
};

const S = { data: null, game: null, flip: false, legal: [], final: null, layer: -1, head: -1, q: null, view: "attn", rel: "att", stale: true, visible: false, busy: false };

const board = new Board($("iboard"), { onMove: () => {}, legalFrom: () => [] });
const heat = document.createElement("div");
heat.className = "heat-layer";
board.el.insertBefore(heat, board.el.querySelector(".mark-layer"));
const labels = document.createElement("div"); // percentages sit above the pieces
labels.className = "heat-labels";
board.el.appendChild(labels);
board.el.classList.add("inspect");

const pct = (x) => `${Math.round(x * 100)}%`;
const mIdx = (sq) => sqIndex(sq) ^ (S.flip ? 56 : 0); // display square -> model frame index
const dSq = (i) => sqName(i ^ (S.flip ? 56 : 0)); // model frame index -> display square name

function describe(sq) {
  const p = S.game.get(sq);
  return p ? `the ${p.color === "w" ? "white" : "black"} ${NAMES[p.type]} on ${sq}` : `the empty square ${sq}`;
}

function softmaxAt(logits, off) {
  const xs = S.legal.map((x) => logits[off + x.idx]);
  const m = Math.max(...xs);
  const e = xs.map((x) => Math.exp(x - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
}

// ---------- data

async function inspect() {
  if (S.busy || !S.visible || !S.stale) return;
  S.busy = true;
  S.stale = false;
  $("inside").classList.add("updating");
  const game = store.game, model = store.model;
  try {
    const e = encode(game);
    const legal = legalMoves(game, e.flip);
    if (!legal.length) { S.data = null; render(); return; }
    const d = await net.inspect(model, e);
    if (S.stale) return; // the position moved on while this ran
    S.data = { ...d, model };
    S.game = new Chess(game.fen()); // a snapshot: the shared game moves on
    S.flip = e.flip;
    S.legal = legal;
    S.lens = Array.from({ length: d.L }, (_, l) => softmaxAt(d.layerPolicy, l * 4096));
    const fin = S.lens[d.L - 1];
    S.final = fin.indexOf(Math.max(...fin));
    if (S.layer >= d.L || S.layer < 0) S.layer = d.L - 1;
    S.q = legal[S.final].m.from;
    $("ilayer").max = d.L;
    $("inside").dataset.fen = S.game.fen();
    render();
  } catch (err) {
    $("isum").textContent = "Could not run the model: " + err.message;
  } finally {
    S.busy = false;
    if (S.stale) inspect();
    else $("inside").classList.remove("updating");
  }
}

function invalidate() {
  S.stale = true;
  if (S.data) $("inside").classList.add("updating");
  inspect();
}

// ---------- rendering

function render() {
  renderArch();
  if (!S.data) { $("lens").innerHTML = ""; $("isum").textContent = "No legal moves in this position."; return; }
  board.setPosition(S.game, null);
  if (board.white !== (store.human === "w")) board.flip();
  renderLens();
  renderBoard();
  renderHeads();
  $("ilayer").value = S.layer + 1;
  $("ilayer-t").textContent = `Layer ${S.layer + 1} of ${S.data.L}`;
}

function renderLens() {
  const { L } = S.data, fm = S.legal[S.final].m;
  let first = L - 1;
  while (first > 0 && argmax(S.lens[first - 1]) === S.final) first--;
  $("lens").innerHTML = S.lens.map((p, l) => {
    const top = argmax(p), san = S.legal[top].m.san, mine = top === S.final;
    return `<button class="lc${mine ? " hit" : ""}" data-l="${l}" aria-pressed="${l === S.layer}" aria-label="Layer ${l + 1}: plays ${san}, ${pct(p[S.final])} on ${fm.san}">` +
      `<span class="lb"><i style="height:${Math.max(2, p[S.final] * 100)}%"></i></span><span class="lm">${san}</span><span class="ln">${l + 1}</span></button>`;
  }).join("");
  $("lens-cap").textContent = first === 0
    ? `It plays ${fm.san} from the first layer on. Each bar is the chance it gives ${fm.san} at that depth.`
    : `${fm.san} becomes its first choice at layer ${first + 1} of ${L}. Each bar is the chance it gives ${fm.san} at that depth; the move under it is its favourite there.`;
}

const argmax = (a) => a.indexOf(Math.max(...a));

/** Heat over the 64 display squares for the current view, as {sq: value 0..1}. */
function heatMap(head) {
  const { attn, rel, H } = S.data;
  const q = mIdx(S.q), out = new Float32Array(64);
  if (S.view === "attn") {
    const base = S.layer * H * 4096 + q * 64;
    const hs = head < 0 ? [...Array(H).keys()] : [head];
    for (const h of hs) for (let j = 0; j < 64; j++) out[j] += attn[base + h * 4096 + j] / hs.length;
  } else {
    for (const r of RELS.find((x) => x.id === S.rel).ids) for (let j = 0; j < 64; j++) out[j] = Math.max(out[j], rel[r * 4096 + q * 64 + j]);
  }
  return out; // model frame
}

function renderBoard() {
  const v = heatMap(S.head);
  const max = Math.max(...v, 1e-9);
  const cells = [], labs = [];
  const ranked = [...v.keys()].sort((a, b) => v[b] - v[a]);
  const labelled = new Set(S.view === "attn" ? ranked.slice(0, 3) : []);
  for (let j = 0; j < 64; j++) {
    const sq = dSq(j), [x, y] = board.xy(sqIndex(sq));
    const a = S.view === "attn" ? Math.pow(v[j] / max, 0.75) : v[j];
    if (a < 0.02 && !labelled.has(j)) continue;
    cells.push(`<div class="ht" style="--x:${x};--y:${y};--a:${a.toFixed(3)}"></div>`);
    if (labelled.has(j)) labs.push(`<div class="hl" style="--x:${x};--y:${y}"><b>${pct(v[j])}</b></div>`);
  }
  const [qx, qy] = board.xy(sqIndex(S.q));
  cells.push(`<div class="qsq" style="--x:${qx};--y:${qy}"></div>`);
  heat.innerHTML = cells.join("");
  labels.innerHTML = labs.join("");
  const top = S.legal[argmax(S.lens[S.layer])].m;
  board.renderArrows([{ from: top.from, to: top.to, w: 0.75 }]);
  // Summary sentence.
  const who = describe(S.q);
  if (S.view === "attn") {
    const where = ranked.slice(0, 3).map((j) => `${dSq(j)} (${pct(v[j])})`).join(", ");
    const hl = S.head < 0 ? "all heads averaged" : `head ${S.head + 1}`;
    $("isum").textContent = `Layer ${S.layer + 1}, ${hl}: ${who} looks most at ${where}.`;
  } else {
    const r = RELS.find((x) => x.id === S.rel);
    const sqs = [...v.keys()].filter((j) => v[j] > 0).map(dSq);
    $("isum").textContent = sqs.length ? `${cap(who)} ${r.verb} ${sqs.join(", ")}.` : `${cap(who)}: none in this position.`;
  }
}

const cap = (s) => s[0].toUpperCase() + s.slice(1);

function renderHeads() {
  const el = $("heads");
  el.hidden = S.view !== "attn";
  $("rels").hidden = S.view !== "rel";
  $("ilayer").parentElement.hidden = S.view !== "attn";
  if (S.view !== "attn") return;
  const { H } = S.data;
  const thumb = (h) => {
    const v = heatMap(h), max = Math.max(...v, 1e-9);
    let g = "";
    for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) {
      const f = board.white ? x : 7 - x, r = board.white ? 7 - y : y;
      const j = mIdx(sqName(r * 8 + f));
      g += `<i style="--a:${Math.pow(v[j] / max, 0.75).toFixed(2)}"${sqName(r * 8 + f) === S.q ? ' class="q"' : ""}></i>`;
    }
    return g;
  };
  el.innerHTML = [-1, ...Array(H).keys()].map((h) =>
    `<button class="hd" data-h="${h}" aria-pressed="${h === S.head}"><span class="mini">${thumb(h)}</span><span>${h < 0 ? "All" : "Head " + (h + 1)}</span></button>`).join("");
}

function renderArch() {
  const a = ARCH[store.model];
  const L = a.L;
  $("arch").innerHTML = [
    ["Board", "64 squares, always seen from the side to move"],
    ["Tokens", `piece, square, castling and en passant embeddings: 64 × ${a.d}`],
    [`${L} layers`, `8-head attention biased by piece relations, then a SwiGLU MLP (${a.hid} wide)`, true],
    ["Policy head", "from-square × to-square: a score for each of 4,096 moves"],
    ["Value head", a.value],
  ].map(([t, d, stack]) => `<li${stack ? ' class="stack-l"' : ""}><b>${t}</b><span>${d}</span>${stack ? `<span class="ticks">${Array.from({ length: L }, (_, l) => `<i${S.data && l === S.layer ? ' class="on"' : ""}></i>`).join("")}</span>` : ""}</li>`).join("");
  $("arch-p").textContent = `${a.params} parameters`;
}

// ---------- controls

$("lens").addEventListener("click", (e) => {
  const b = e.target.closest(".lc");
  if (!b) return;
  S.layer = +b.dataset.l;
  render();
});
$("ilayer").addEventListener("input", (e) => { S.layer = +e.target.value - 1; render(); });
$("heads").addEventListener("click", (e) => {
  const b = e.target.closest(".hd");
  if (!b) return;
  S.head = +b.dataset.h;
  render();
});
$("iview").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  S.view = b.dataset.v;
  for (const x of $("iview").querySelectorAll("button")) x.setAttribute("aria-pressed", String(x === b));
  render();
});
$("rels").innerHTML = RELS.map((r) => `<button data-r="${r.id}" aria-pressed="${r.id === S.rel}">${r.label}</button>`).join("");
$("rels").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  S.rel = b.dataset.r;
  for (const x of $("rels").querySelectorAll("button")) x.setAttribute("aria-pressed", String(x === b));
  render();
});
board.el.addEventListener("pointerdown", (e) => {
  if (!S.data) return;
  const sq = board.sqAt(e);
  if (!sq) return;
  S.q = sq;
  renderBoard();
  renderHeads();
});

store.on("position", invalidate);
store.on("settings", ({ key }) => { if (key === "model") invalidate(); if (key === "model") renderArch(); if (key === "human" && S.data) render(); });
const io = new IntersectionObserver((es) => {
  S.visible = es.some((x) => x.isIntersecting);
  if (S.visible) inspect();
}, { rootMargin: "200px" });
io.observe($("inside"));
renderArch();
