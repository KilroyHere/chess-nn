// The board: squares, pieces that slide between squares, click or drag to move, legal-move dots,
// last-move and check highlights, and an SVG layer for arrows (the model's candidate moves).
import { sqIndex, sqName } from "./net.js";

const FILES = "abcdefgh";

export class Board {
  /** el: container. onMove(from, to) is called for a user move; legalFrom(sq) lists where a piece may go;
   * onSquare(sq) hears every square pressed (the lenses use it to pick the square they look from). */
  constructor(el, { onMove, legalFrom, onSquare, onHover }) {
    this.el = el;
    this.onHover = onHover; // onHover(square or null) as the pointer moves over the board
    this.emph = null; // "fromto" of the arrow to emphasise, or null
    this.onMove = onMove;
    this.onSquare = onSquare;
    this.legalFrom = legalFrom; // sq -> [target squares]
    this.white = true; // orientation
    this.pieces = new Map(); // square -> img
    el.classList.add("board");
    el.innerHTML = `<div class="sq-layer"></div><div class="heat-layer"></div><div class="mark-layer"></div><div class="pc-layer"></div>
      <svg class="arrows" viewBox="0 0 8 8" aria-hidden="true"><defs></defs><g></g></svg><div class="heat-labels"></div><div class="tip" hidden></div>`;
    this.tipEl = el.querySelector(".tip");
    this.heatLayer = el.querySelector(".heat-layer");
    this.labelLayer = el.querySelector(".heat-labels");
    this.sqLayer = el.querySelector(".sq-layer");
    this.markLayer = el.querySelector(".mark-layer");
    this.pcLayer = el.querySelector(".pc-layer");
    this.svg = el.querySelector(".arrows g");
    this.drawSquares();
    this.selected = null;
    this.bindInput();
  }

  // Board coordinates (0..7 from the viewer's top-left) of a square index.
  xy(i) {
    const f = i & 7, r = i >> 3;
    return this.white ? [f, 7 - r] : [7 - f, r];
  }

  drawSquares() {
    let h = "";
    for (let y = 0; y < 8; y++) {
      for (let x = 0; x < 8; x++) {
        const f = this.white ? x : 7 - x, r = this.white ? 7 - y : y;
        const dark = (f + r) % 2 === 0;
        const lab = (y === 7 ? `<span class="cf">${FILES[f]}</span>` : "") + (x === 0 ? `<span class="cr">${r + 1}</span>` : "");
        h += `<div class="sq ${dark ? "d" : "l"}" style="--x:${x};--y:${y}">${lab}</div>`;
      }
    }
    this.sqLayer.innerHTML = h;
  }

  flip() {
    this.white = !this.white;
    this.drawSquares();
    for (const [sq, img] of this.pieces) this.place(img, sqIndex(sq));
    this.renderMarks();
    this.renderArrows(this.lastArrows || []);
    this.setHeat(this.lastHeat || [], this.lastQuery);
  }

  /** Heat overlay: cells [{sq, a (0..1), label}], plus an outlined square q. */
  setHeat(cells, q = null) {
    this.lastHeat = cells;
    this.lastQuery = q;
    const h = [], l = [];
    for (const c of cells) {
      const [x, y] = this.xy(sqIndex(c.sq));
      if (c.a > 0.01) h.push(`<div class="ht" style="--x:${x};--y:${y};--a:${c.a.toFixed(3)}"></div>`);
      if (c.label) l.push(`<div class="hl" style="--x:${x};--y:${y}"><b>${c.label}</b></div>`);
    }
    if (q) { const [x, y] = this.xy(sqIndex(q)); h.push(`<div class="qsq" style="--x:${x};--y:${y}"></div>`); }
    this.heatLayer.innerHTML = h.join("");
    this.labelLayer.innerHTML = l.join("");
  }

  place(img, i) {
    const [x, y] = this.xy(i);
    img.style.transform = `translate(${x * 100}%, ${y * 100}%)`;
  }

  pieceEl(color, type) {
    const img = document.createElement("img");
    img.className = "pc";
    img.alt = "";
    img.draggable = false;
    img.src = `pieces/${color}${type.toUpperCase()}.svg`;
    img.dataset.p = color + type;
    return img;
  }

  /** Show the position of a chess.js game; pieces of the last move slide. */
  setPosition(game, last) {
    const want = new Map();
    for (const row of game.board()) for (const p of row) if (p) want.set(p.square, p.color + p.type);
    const next = new Map();
    // The last move's piece slides from its old square.
    if (last && this.pieces.has(last.from)) {
      const img = this.pieces.get(last.from);
      this.pieces.delete(last.from);
      if (this.pieces.has(last.to)) this.pieces.get(last.to).remove();
      this.pieces.delete(last.to);
      const p = want.get(last.to);
      if (p && img.dataset.p !== p) { img.src = `pieces/${p[0]}${p[1].toUpperCase()}.svg`; img.dataset.p = p; }
      next.set(last.to, img);
      this.place(img, sqIndex(last.to));
      if (last.flags && (last.flags.includes("k") || last.flags.includes("q"))) { // castling: the rook too
        const r = last.to[1];
        const [rf, rt] = last.flags.includes("k") ? ["h" + r, "f" + r] : ["a" + r, "d" + r];
        const rook = this.pieces.get(rf);
        if (rook) { this.pieces.delete(rf); next.set(rt, rook); this.place(rook, sqIndex(rt)); }
      }
    }
    for (const [sq, img] of this.pieces) {
      if (!next.has(sq) && want.get(sq) === img.dataset.p) next.set(sq, img);
      else img.remove();
    }
    for (const [sq, p] of want) {
      if (next.has(sq)) continue;
      const img = this.pieceEl(p[0], p[1]);
      img.classList.add("no-anim");
      this.place(img, sqIndex(sq));
      this.pcLayer.appendChild(img);
      requestAnimationFrame(() => img.classList.remove("no-anim"));
      next.set(sq, img);
    }
    this.pieces = next;
    this.last = last || null;
    this.check = game.inCheck() ? game.board().flat().find((p) => p && p.type === "k" && p.color === game.turn()).square : null;
    this.selected = null;
    this.renderMarks();
  }

  renderMarks() {
    const m = [];
    const box = (sq, cls) => { const [x, y] = this.xy(sqIndex(sq)); m.push(`<div class="mk ${cls}" style="--x:${x};--y:${y}"></div>`); };
    if (this.last) { box(this.last.from, "last"); box(this.last.to, "last"); }
    if (this.check) box(this.check, "check");
    if (this.selected) {
      box(this.selected, "sel");
      for (const t of this.legalFrom(this.selected)) box(t, this.pieces.has(t) ? "cap" : "dot");
    }
    this.markLayer.innerHTML = m.join("");
  }

  /** Emphasise one move's arrow (drawing it if absent) and fade the rest; emphasize(null) clears. */
  emphasize(from, to) {
    this.emph = from ? from + to : null;
    this.renderArrows(this.lastArrows || []);
  }

  /** A small label over a square (null hides it). Text only. */
  tip(sq, text) {
    if (!sq || !text) { this.tipEl.hidden = true; return; }
    const [x, y] = this.xy(sqIndex(sq)), t = this.tipEl;
    t.textContent = text;
    t.hidden = false;
    // Above the square (below it on the top rank), kept inside the board at the edges.
    const ax = x < 2 ? x * 12.5 : x > 5 ? (x + 1) * 12.5 : (x + 0.5) * 12.5, tx = x < 2 ? "0" : x > 5 ? "-100%" : "-50%";
    t.style.left = `${ax}%`;
    t.style.top = `${(y < 1 ? y + 1 : y) * 12.5}%`;
    t.style.transform = `translate(${tx}, ${y < 1 ? "4px" : "calc(-100% - 4px)"})`;
  }

  /** arrows: [{from, to, w (0..1 weight), cls}] drawn heaviest last. */
  renderArrows(arrows) {
    this.lastArrows = arrows;
    if (this.emph) {
      const hit = arrows.some((a) => a.from + a.to === this.emph);
      arrows = arrows.map((a) => (a.from + a.to === this.emph ? { ...a, w: Math.max(a.w, 0.8), op: 1, cls: (a.cls || "") + " hl" } : { ...a, op: 0.14 }));
      if (!hit) arrows.push({ from: this.emph.slice(0, 2), to: this.emph.slice(2, 4), w: 0.8, op: 1, cls: "hl" });
    }
    const c = (sq) => { const [x, y] = this.xy(sqIndex(sq)); return [x + 0.5, y + 0.5]; };
    this.svg.innerHTML = [...arrows].sort((a, b) => (a.op === 1) - (b.op === 1) || a.w - b.w).map((a) => {
      const [x1, y1] = c(a.from), [x2, y2] = c(a.to);
      const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy), ux = dx / len, uy = dy / len;
      const sw = 0.07 + 0.16 * a.w, head = 0.2 + 0.22 * a.w;
      const ex = x2 - ux * head * 0.9, ey = y2 - uy * head * 0.9;
      const sx = x1 + ux * 0.18, sy = y1 + uy * 0.18;
      const px = -uy * head * 0.62, py = ux * head * 0.62;
      const op = (0.35 + 0.6 * a.w).toFixed(2);
      return `<g class="arw ${a.cls || ""}" opacity="${a.op ?? op}"><line x1="${sx}" y1="${sy}" x2="${ex}" y2="${ey}" stroke-width="${sw}"/>` +
        `<polygon points="${x2 - ux * 0.06},${y2 - uy * 0.06} ${ex + px},${ey + py} ${ex - px},${ey - py}"/></g>`;
    }).join("");
  }

  sqAt(ev) {
    const r = this.el.getBoundingClientRect();
    const x = Math.floor(((ev.clientX - r.left) / r.width) * 8), y = Math.floor(((ev.clientY - r.top) / r.height) * 8);
    if (x < 0 || x > 7 || y < 0 || y > 7) return null;
    const f = this.white ? x : 7 - x, rk = this.white ? 7 - y : y;
    return sqName(rk * 8 + f);
  }

  bindInput() {
    let drag = null;
    this.el.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) return;
      const sq = this.sqAt(ev);
      if (!sq) return;
      if (this.onSquare) this.onSquare(sq);
      if (this.selected && this.legalFrom(this.selected).includes(sq)) {
        const from = this.selected;
        this.selected = null;
        this.renderMarks();
        this.onMove(from, sq);
        return;
      }
      if (this.pieces.has(sq) && this.legalFrom(sq).length) {
        this.selected = sq;
        this.renderMarks();
        const img = this.pieces.get(sq);
        const r = this.el.getBoundingClientRect();
        drag = { sq, img, r, moved: false };
        this.el.setPointerCapture(ev.pointerId);
        ev.preventDefault();
      } else {
        this.selected = null;
        this.renderMarks();
      }
    });
    let hoverSq = null;
    this.el.addEventListener("pointermove", (ev) => {
      if (!drag) {
        const sq = ev.pointerType === "mouse" ? this.sqAt(ev) : null;
        if (sq !== hoverSq) { hoverSq = sq; if (this.onHover) this.onHover(sq); }
        return;
      }
      const { img, r } = drag;
      const s = r.width / 8;
      drag.moved = true;
      img.classList.add("drag");
      img.style.transform = `translate(${ev.clientX - r.left - s / 2}px, ${ev.clientY - r.top - s / 2}px)`;
    });
    const end = (ev) => {
      if (!drag) return;
      const { sq, img, moved } = drag;
      drag = null;
      img.classList.remove("drag");
      const to = this.sqAt(ev);
      if (moved && to && to !== sq && this.legalFrom(sq).includes(to)) {
        img.classList.add("no-anim");
        this.place(img, sqIndex(to));
        requestAnimationFrame(() => img.classList.remove("no-anim"));
        this.selected = null;
        this.renderMarks();
        this.onMove(sq, to);
      } else {
        this.place(img, sqIndex(sq));
      }
    };
    this.el.addEventListener("pointerleave", () => { if (hoverSq && this.onHover) { hoverSq = null; this.onHover(null); } });
    this.el.addEventListener("pointerup", end);
    this.el.addEventListener("pointercancel", end);
  }
}
