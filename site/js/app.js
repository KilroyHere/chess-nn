// The game: board input, the model's replies, controls, status and the move list.
// Everything drawn over the board (arrows, heat) belongs to the lenses (lens.js).
import { Board } from "./board.js";
import { MODELS, net } from "./net.js";
import { analyse, lookahead, mcts, onePass } from "./search.js";
import { store } from "./store.js";

const $ = (id) => document.getElementById(id);
export const ELO = { n9: { pass: 2459, look: 2574, mcts: 2912 }, m1: { pass: 2347, look: 2454, mcts: 2819 } };
const MODE_TEXT = {
  pass: "One forward pass, then its most likely legal move.",
  look: "Checks its top 5 moves one move deeper: 6 passes per move.",
  mcts: "Tree search guided by the network: 128 passes per move.",
};

let token = 0; // bumps whenever the position or settings change, so stale work is dropped
export const state = { thinking: false };

export const board = new Board($("board"), {
  onMove: (from, to) => humanMove(from, to),
  legalFrom: (sq) => {
    if (state.thinking || store.game.isGameOver() || store.game.turn() !== store.human) return [];
    return [...new Set(store.game.moves({ square: sq, verbose: true }).map((m) => m.to))];
  },
  onSquare: (sq) => store.emit("square", sq),
  onHover: (sq) => store.emit("hover", sq),
});

function humanMove(from, to) {
  const m = store.game.moves({ square: from, verbose: true }).find((x) => x.to === to);
  if (!m) return;
  store.move({ from, to, promotion: m.promotion ? "q" : undefined });
}

export function setStatus(text) { $("status").textContent = text; }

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

// Analyse every position; move when it is the model's turn.
async function refresh() {
  const my = ++token;
  const g = store.game;
  store.analysis = null;
  renderMoves();
  $("undo").disabled = !g.history().length;
  const over = resultText(g);
  $("result").textContent = over;
  $("result").hidden = !over;
  if (over) { setStatus("Game over"); store.emit("analysis", null); return; }
  const model = store.model;
  setStatus(net.backend[model] ? "Thinking" : `Loading the ${MODELS[model].label} model`);
  let a;
  try { a = await analyse(model, g); } catch (e) { setStatus("Could not run the model: " + e.message); return; }
  if (my !== token) return;
  const be = net.backend[model] === "webgpu" ? "WebGPU" : "WebAssembly";
  setStatus(`${MODELS[model].label} model · one pass ${a.ms.toFixed(0)} ms · ${be}`);
  store.analysis = { ...a, fen: g.fen(), model };
  store.emit("analysis", store.analysis);
  if (g.turn() !== store.human) engineMove(my, a);
}

async function engineMove(my, a) {
  state.thinking = true;
  store.emit("thinking", true);
  const model = store.model, g = store.game, t0 = performance.now();
  try {
    let r;
    if (store.mode === "pass") r = await onePass(model, g, a);
    else if (store.mode === "look") {
      setStatus("Looking one move deeper at its top 5");
      r = await lookahead(model, g, 5, 2, a);
    } else {
      r = await mcts(model, g, {
        sims: 128,
        cancelled: () => my !== token,
        onProgress: (n, root) => {
          if (my !== token) return;
          setStatus(`Searching · ${n} of 128 simulations`);
          store.emit("search-progress", root);
        },
      });
    }
    if (my !== token) return;
    const wait = 350 - (performance.now() - t0);
    if (wait > 0) await new Promise((res) => setTimeout(res, wait));
    if (my !== token) return;
    state.thinking = false;
    store.move({ from: r.move.from, to: r.move.to, promotion: r.move.promotion });
  } catch (e) {
    setStatus("Could not run the model: " + e.message);
  } finally {
    if (my === token) { state.thinking = false; store.emit("thinking", false); }
  }
}

store.on("position", ({ game, last }) => { state.thinking = false; board.setPosition(game, last); refresh(); });

// ---------- controls

export function segmented(id, onPick) {
  const el = $(id);
  el.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b || b.getAttribute("aria-pressed") === "true") return;
    for (const x of el.querySelectorAll("button")) x.setAttribute("aria-pressed", String(x === b));
    onPick(b.dataset.v);
  });
}

function renderModeInfo() {
  $("mode-text").textContent = MODE_TEXT[store.mode];
  $("mode-elo").textContent = `${ELO[store.model][store.mode]} Elo`;
}

const restart = () => { token++; state.thinking = false; refresh(); };
segmented("model", (v) => { store.set("model", v); renderModeInfo(); restart(); });
segmented("mode", (v) => { store.set("mode", v); renderModeInfo(); if (store.game.turn() !== store.human) restart(); });
segmented("side", (v) => {
  store.set("human", v);
  if ((v === "w") !== board.white) board.flip();
  restart();
});
$("new").addEventListener("click", () => { token++; store.reset(); });
$("undo").addEventListener("click", () => {
  token++;
  // Take back to the last position where it is your move.
  const n = store.game.turn() === store.human ? 2 : 1;
  store.undo(Math.min(n, store.game.history().length));
});
$("flip").addEventListener("click", () => board.flip());

net.onProgress((m) => {
  if (m.name !== store.model || net.backend[m.name]) return;
  const mb = (x) => (x / 1e6).toFixed(1);
  setStatus(m.total ? `Loading the ${MODELS[m.name].label} model · ${mb(m.loaded)} of ${mb(m.total)} MB` : `Loading the ${MODELS[m.name].label} model · ${mb(m.loaded)} MB`);
});

renderModeInfo();
board.setPosition(store.game, null);
refresh();
