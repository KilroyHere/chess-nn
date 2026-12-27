// "What's inside": five findings from the interpretability study, each shown live on the board.
// Every stop loads a position and opens a lens (showMe in lens.js); the bar under the board carries
// the caption and Back / Next. Positions were picked by running this page's own ONNX model in Python
// (numbers in the captions are what the 9M model gives on them); the general claims come from
// experiments/interp/PHASE_A_REPORT.md.
import { showMe } from "./lens.js";
import { store } from "./store.js";

const $ = (id) => document.getElementById(id);
const START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const PIN = "r1bqkb1r/pppn1ppp/4pn2/3p2B1/2PP4/2N5/PP2PPPP/R2QKBNR w KQkq - 4 5";
const QUEEN = "1b2r1k1/1b2Qpp1/2q4p/p7/2P5/1P3P1N/P5PP/3R3K w - - 3 30";
const QUEEN_SAFE = "1b4k1/1b2Qpp1/2q4p/p7/2P5/1P3P1N/P5PP/3R3K w - - 3 30";
const LEGAL = "rn1qkbnr/ppp2p1p/3p2p1/4p3/2B1P1b1/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 0 5";

export const STOPS = [
  { id: "told", title: "It is told the geometry",
    show: { fen: PIN, lens: "relations", q: "g5", rel: "xo" },
    caption: "The bishop on g5 sees through the f6 knight to the queen on d8: a pin. The network does not have to work that out; it is handed to it as a fact before the first layer." },
  { id: "lookup", title: "Its first layer is a lookup table",
    show: { fen: START, lens: "layers", sub: "attention", layer: 0, head: 6, q: "g1" },
    caption: "Layer 1, head 7, looking from the knight on g1: most of its attention stays on g1 itself. Click other pieces: each one mostly looks at its own square." },
  { id: "queen", title: "One head watches for a queen in danger",
    show: { fen: QUEEN, lens: "layers", sub: "attention", layer: 12, head: 4, q: "h1" },
    alt: { label: "Take the rook away", show: { fen: QUEEN_SAFE, lens: "layers", sub: "attention", layer: 12, head: 4, q: "h1" },
      caption: "Same position without the rook on e8: the queen is safe, and the same head from the same square gives it 17% of its attention." },
    caption: "The last layer's head 5, looking from the king on h1: 89% of its attention is on the queen on e7, attacked by the rook on e8. Take the rook away to compare." },
  { id: "dropped", title: "It finds the right move, then drops it",
    show: { fen: LEGAL, lens: "layers", sub: "choice", layer: 11 },
    caption: "L\u00e9gal's trap: Nxe5! gives up the queen for a mate. Layers 11 and 12 favour Nxe5 (72% at layer 12); the last layer switches to d4. Press \u25b6 to watch it happen." },
  { id: "search", title: "Search catches what one pass drops",
    show: { fen: LEGAL, lens: "search", sims: 128 },
    caption: "The same position with 128 simulations of tree search: by trying each idea and judging what follows, the search finds Nxe5. Arrows show where it spent its time." },
];

let cur = -1, alt = false, expectFen = null;

function go(i, useAlt = false) {
  cur = i; alt = useAlt;
  const s = STOPS[i], v = useAlt ? s.alt : s;
  expectFen = v.show.fen;
  showMe(v.show);
  for (const c of document.querySelectorAll(".stop")) c.toggleAttribute("data-on", c.dataset.stop === s.id);
  renderBar();
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  $("studio").scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
}

function renderBar() {
  const bar = $("tourbar");
  if (cur < 0) { bar.hidden = true; return; }
  const s = STOPS[cur], v = alt ? s.alt : s;
  bar.hidden = false;
  bar.innerHTML = `<p class="tb-h"><span>Finding ${cur + 1} of ${STOPS.length}</span> ${s.title}</p>
    <p class="tb-c">${v.caption}</p>
    <div class="tb-row">
      <button class="btn" data-t="prev"${cur === 0 ? " disabled" : ""}>\u2190 Back</button>
      ${s.alt ? `<button class="btn" data-t="alt">${alt ? "Put the rook back" : s.alt.label}</button>` : ""}
      <button class="btn" data-t="next">${cur === STOPS.length - 1 ? "Done" : "Next \u2192"}</button>
      <button class="btn tb-x" data-t="close" aria-label="Close the tour">\u2715</button>
    </div>`;
}

$("tourbar").addEventListener("click", (e) => {
  const t = e.target.closest("button")?.dataset.t;
  if (!t) return;
  if (t === "prev" && cur > 0) go(cur - 1);
  else if (t === "next") { if (cur < STOPS.length - 1) go(cur + 1); else { cur = -1; renderBar(); $("inside").scrollIntoView({ block: "start" }); } }
  else if (t === "alt") go(cur, !alt);
  else if (t === "close") { cur = -1; renderBar(); for (const c of document.querySelectorAll(".stop")) c.removeAttribute("data-on"); }
});

document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-show]");
  if (!b) return;
  const i = STOPS.findIndex((s) => s.id === b.dataset.show);
  if (i >= 0) go(i);
});

// Leaving the tour's position (a move, a new game, an example) hides the caption: it no longer applies.
const key = (fen) => fen.split(" ").slice(0, 4).join(" ");
store.on("position", ({ game }) => {
  if (cur >= 0 && key(game.fen()) !== key(expectFen)) { cur = -1; renderBar(); for (const c of document.querySelectorAll(".stop")) c.removeAttribute("data-on"); }
});
