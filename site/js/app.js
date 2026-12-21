// Play section: wires the shared position, the board, the models and the controls.
import { Board } from "./board.js";
import { MODELS, net } from "./net.js";
import { analyse, lookahead, mcts, onePass } from "./search.js";
import { store } from "./store.js";

const $ = (id) => document.getElementById(id);
const ELO = { n9: { pass: 2459, look: 2574, mcts: 2912 }, m1: { pass: 2347, look: 2454, mcts: 2819 } };
const MODE_TEXT = {
  pass: "One forward pass, then the most likely legal move. No search at all.",
  look: "Looks one move deeper at its top 5 ideas with the value head: 6 passes per move.",
  mcts: "Tree search guided by the network: 128 evaluations per move.",
};
const pct = (x) => `${Math.round(x * 100)}%`;

let token = 0; // bumps whenever the position or settings change, so stale work is dropped
let thinking = false;

const board = new Board($("board"), {
  onMove: (from, to) => humanMove(from, to),
  legalFrom: (sq) => {
    if (thinking || store.game.isGameOver() || store.game.turn() !== store.human) return [];
    return [...new Set(store.game.moves({ square: sq, verbose: true }).map((m) => m.to))];
  },
});

function humanMove(from, to) {
  const m = store.game.moves({ square: from, verbose: true }).find((x) => x.to === to);
  if (!m) return;
  store.move({ from, to, promotion: m.promotion ? "q" : undefined });
}

// ---------- panel rendering

function setStatus(text) { $("status").textContent = text; }

function renderEval(a) {
  // Shown from White's side: the model reports for the side to move.
  const [w, d, l] = a.flip ? [a.wdl[2], a.wdl[1], a.wdl[0]] : a.wdl;
  $("ev-w").style.width = pct(w);
  $("ev-d").style.width = pct(d);
  $("ev-b").style.width = pct(l);
  $("ev-wt").textContent = pct(w);
  $("ev-dt").textContent = pct(d);
  $("ev-bt").textContent = pct(l);
}

function renderTop(a, extra) {
  const rows = (extra || a.moves.slice(0, 5).map((x) => ({ san: x.m.san, v: x.p, label: pct(x.p) })));
  $("top").innerHTML = rows.map((r, i) =>
    `<li data-i="${i}"><span class="san">${r.san}</span><span class="bar"><i style="width:${Math.max(2, r.v * 100)}%"></i></span><span class="num">${r.label}</span></li>`).join("");
}

function arrowsFrom(list) {
  const max = Math.max(...list.map((x) => x.v), 1e-9);
  return list.filter((x) => x.v / max > 0.08).slice(0, 5).map((x, i) => ({ from: x.m.from, to: x.m.to, w: x.v / max, cls: i === 0 ? "top" : "" }));
}

function renderMoves() {
  const h = store.game.history();
  let s = "";
  for (let i = 0; i < h.length; i += 2) s += `<li><span class="no">${i / 2 + 1}.</span><span>${h[i]}</span><span>${h[i + 1] || ""}</span></li>`;
  $("moves").innerHTML = s;
  $("moves").scrollTop = $("moves").scrollHeight;
}

function resultText(g) {
  if (g.isCheckmate()) return g.turn() === "w" ? "Black wins by checkmate" : "White wins by checkmate";
  if (g.isStalemate()) return "Draw by stalemate";
  if (g.isThreefoldRepetition()) return "Draw by repetition";
  if (g.isInsufficientMaterial()) return "Draw: insufficient material";
  if (g.isDraw()) return "Draw by the fifty-move rule";
  return "";
}

// ---------- the loop: analyse every position, move when it is the model's turn

async function refresh() {
  const my = ++token;
  const g = store.game;
  renderMoves();
  $("undo").disabled = !g.history().length;
  const over = resultText(g);
  $("result").textContent = over;
  $("result").hidden = !over;
  if (over) { board.renderArrows([]); setStatus("Game over"); return; }
  const model = store.model;
  setStatus(net.backend[model] ? "Thinking" : `Loading the ${MODELS[model].label} model`);
  let a;
  try { a = await analyse(model, g); } catch (e) { setStatus("Could not run the model: " + e.message); return; }
  if (my !== token) return;
  renderEval(a);
  renderTop(a);
  if ($("ideas").checked || g.turn() !== store.human) board.renderArrows(arrowsFrom(a.moves.map((x) => ({ m: x.m, v: x.p }))));
  else board.renderArrows([]);
  const be = net.backend[model] === "webgpu" ? "WebGPU" : "WebAssembly";
  setStatus(`${MODELS[model].label} model · one pass ${a.ms.toFixed(0)} ms · ${be}`);
  store.emit("analysis", a);
  if (g.turn() !== store.human) engineMove(my, a);
}

async function engineMove(my, a) {
  thinking = true;
  const model = store.model, g = store.game, t0 = performance.now();
  try {
    let r;
    if (store.mode === "pass") r = await onePass(model, g, a);
    else if (store.mode === "look") {
      setStatus("Looking one move deeper at its top 5");
      r = await lookahead(model, g, 5, 2, a);
      if (my !== token) return;
      renderTop(a, [...r.candidates].sort((x, y) => y.score - x.score).map((c) => ({ san: c.m.san, v: c.win, label: `${pct(c.win)} win` })));
    } else {
      r = await mcts(model, g, {
        sims: 128,
        onProgress: (n, root) => {
          if (my !== token) return;
          setStatus(`Searching · ${n} of 128 simulations`);
          const tot = root.N.reduce((s, x) => s + x, 0) || 1;
          board.renderArrows(arrowsFrom(root.moves.map((m, i) => ({ m, v: root.N[i] / tot }))));
        },
      });
      if (my !== token) return;
      const tot = r.visits.reduce((s, x) => s + x.n, 0) || 1;
      renderTop(a, r.visits.slice(0, 5).map((v) => ({ san: v.m.san, v: v.n / tot, label: `${v.n} visits` })));
    }
    if (my !== token) return;
    const wait = 350 - (performance.now() - t0);
    if (wait > 0) await new Promise((res) => setTimeout(res, wait));
    if (my !== token) return;
    thinking = false;
    store.move({ from: r.move.from, to: r.move.to, promotion: r.move.promotion });
  } catch (e) {
    setStatus("Could not run the model: " + e.message);
  } finally {
    if (my === token) thinking = false;
  }
}

store.on("position", ({ game, last }) => { thinking = false; board.setPosition(game, last); refresh(); });

// ---------- controls

function segmented(id, key, after) {
  const el = $(id);
  el.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b || b.getAttribute("aria-pressed") === "true") return;
    for (const x of el.querySelectorAll("button")) x.setAttribute("aria-pressed", String(x === b));
    store.set(key, b.dataset.v);
    if (after) after(b.dataset.v);
  });
}

function renderModeInfo() {
  $("mode-text").textContent = MODE_TEXT[store.mode];
  $("mode-elo").textContent = `${ELO[store.model][store.mode]} Elo`;
}

segmented("model", "model", () => { renderModeInfo(); token++; thinking = false; refresh(); });
segmented("mode", "mode", () => { renderModeInfo(); if (store.game.turn() !== store.human) { token++; thinking = false; refresh(); } });
segmented("side", "human", (v) => {
  if ((v === "w") !== board.white) board.flip();
  token++; thinking = false; refresh();
});
$("new").addEventListener("click", () => { token++; store.reset(); });
$("undo").addEventListener("click", () => {
  token++;
  // Take back to the last position where it is your move.
  const n = store.game.turn() === store.human ? 2 : 1;
  store.undo(Math.min(n, store.game.history().length));
});
$("flip").addEventListener("click", () => board.flip());
$("ideas").addEventListener("change", () => { token++; refresh(); });

net.onProgress((m) => {
  if (m.name !== store.model || net.backend[m.name]) return;
  const mb = (x) => (x / 1e6).toFixed(1);
  setStatus(m.total ? `Loading the ${MODELS[m.name].label} model · ${mb(m.loaded)} of ${mb(m.total)} MB` : `Loading the ${MODELS[m.name].label} model · ${mb(m.loaded)} MB`);
});

renderModeInfo();
board.setPosition(store.game, null);
refresh();
