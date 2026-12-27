// The game: board input, the model's replies, controls, status and the move list.
// Everything drawn over the board (arrows, heat) belongs to the lenses (lens.js).
import { Board } from "./board.js";
import { MODELS, net } from "./net.js";
import { analyse, lookahead, mcts, onePass } from "./search.js";
import { store } from "./store.js";
import { Chess } from "./vendor/chess.js";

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
/** Switch model from code (the guided tour), keeping the model buttons in step. */
export function setModel(v) {
  if (store.model === v) return;
  for (const x of $("model").querySelectorAll("button")) x.setAttribute("aria-pressed", String(x.dataset.v === v));
  store.set("model", v); renderModeInfo(); restart();
}
segmented("model", (v) => { store.set("model", v); renderModeInfo(); restart(); });
segmented("mode", (v) => { store.set("mode", v); renderModeInfo(); if (store.game.turn() !== store.human) restart(); });
segmented("side", (v) => {
  store.set("human", v);
  if ((v === "w") !== board.white) board.flip();
  restart();
});
$("new").addEventListener("click", () => { token++; $("examples").value = ""; $("pos-note").hidden = true; store.reset(); });
$("undo").addEventListener("click", () => {
  token++;
  // Take back to the last position where it is your move.
  const n = store.game.turn() === store.human ? 2 : 1;
  store.undo(Math.min(n, store.game.history().length));
});
$("flip").addEventListener("click", () => board.flip());

// ---------- positions: curated examples and pasted FEN

export const EXAMPLES = [
  { id: "start", name: "Starting position", fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    note: "The opening position." },
  { id: "legal", name: "L\u00e9gal's trap: a queen sacrifice", fen: "rn1qkbnr/ppp2p1p/3p2p1/4p3/2B1P1b1/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 0 5",
    note: "White to move. Nxe5! gives up the queen: after Bxd1, Bxf7+ Ke7 Nd5 is mate. In our tests one pass plays d4 and 128-simulation search finds Nxe5. Try the Search stage." },
  { id: "opera", name: "Morphy's Opera Game, 1858", fen: "4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 0 16",
    note: "White to move. Morphy played Qb8+!, and after Nxb8, Rd8 was mate. The 9M model finds Qb8+ in one pass." },
  { id: "backrank", name: "Back-rank mate in one", fen: "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
    note: "White to move: the king is shut in by its own pawns." },
  { id: "scholar", name: "Defending against Scholar's mate", fen: "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3",
    note: "Black to move: queen and bishop both aim at f7. Look at f7 in the Relations stage." },
  { id: "pin", name: "A pin: Queen's Gambit, Bg5", fen: "r1bqkb1r/pppn1ppp/4pn2/3p2B1/2PP4/2N5/PP2PPPP/R2QKBNR w KQkq - 4 5",
    note: "White to move: the bishop on g5 pins the f6 knight to the black queen. In Relations, pick g5 and \u201cThrough their piece\u201d." },
  { id: "lucena", name: "Lucena position (rook endgame)", fen: "1K1k4/1P6/8/8/8/8/r7/2R5 w - - 0 1",
    note: "White to move: the classic winning method in rook endgames." },
  { id: "kp", name: "King and pawn endgame", fen: "8/8/8/4k3/8/4K3/4P3/8 w - - 0 1",
    note: "White to move: a lone pawn and the kings." },
];

/** Set up a position for exploring: you get the side to move, so the model waits for you. */
export function loadPosition(fen, note = "") {
  const side = fen.split(" ")[1] === "b" ? "b" : "w";
  token++;
  state.thinking = false;
  store.human = side;
  for (const x of $("side").querySelectorAll("button")) x.setAttribute("aria-pressed", String(x.dataset.v === side));
  if ((side === "w") !== board.white) board.flip();
  $("pos-note").textContent = note;
  $("pos-note").hidden = !note;
  store.reset(fen);
  store.emit("settings", { key: "human", value: side });
}

$("examples").innerHTML = `<option value="">Examples\u2026</option>` + EXAMPLES.map((x) => `<option value="${x.id}">${x.name}</option>`).join("");
$("examples").addEventListener("change", (e) => {
  const x = EXAMPLES.find((y) => y.id === e.target.value);
  if (x) loadPosition(x.fen, x.note);
});
$("fen-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const fen = $("fen").value.trim();
  if (!fen) return;
  try {
    new Chess(fen); // throws on an invalid position
    $("fen-err").hidden = true;
    $("examples").value = "";
    loadPosition(fen, "");
  } catch (err) {
    $("fen-err").textContent = "That is not a valid position (FEN).";
    $("fen-err").hidden = false;
  }
});
$("copy-fen").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText(store.game.fen()); $("copy-fen").textContent = "Copied"; }
  catch (e) { $("fen").value = store.game.fen(); $("copy-fen").textContent = "In the box"; }
  setTimeout(() => { $("copy-fen").textContent = "Copy FEN"; }, 1500);
});

net.onProgress((m) => {
  if (m.name !== store.model || net.backend[m.name]) return;
  const mb = (x) => (x / 1e6).toFixed(1);
  setStatus(m.total ? `Loading the ${MODELS[m.name].label} model · ${mb(m.loaded)} of ${mb(m.total)} MB` : `Loading the ${MODELS[m.name].label} model · ${mb(m.loaded)} MB`);
});

renderModeInfo();
board.setPosition(store.game, null);
refresh();
