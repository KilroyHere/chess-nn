// The one shared position. Every section of the page reads it and listens for changes:
//   store.on("position", ({game, last}) => ...)  store.on("analysis", (a) => ...)
import { Chess } from "./vendor/chess.js";

class Store {
  constructor() {
    this.game = new Chess();
    this.model = "n9";
    this.mode = "pass";
    this.human = "w";
    this.lens = "best";
    this.analysis = null; // the latest one-pass read of the current position (see app.js)
    this.redo = [];
    this.handlers = {};
  }

  on(ev, f) { (this.handlers[ev] ||= new Set()).add(f); return () => this.handlers[ev].delete(f); }
  emit(ev, x) { for (const f of this.handlers[ev] || []) f(x); }

  last() { const h = this.game.history({ verbose: true }); return h[h.length - 1] || null; }
  changed(last) { this.emit("position", { game: this.game, last: last === undefined ? this.last() : last }); }

  move(m) {
    const r = this.game.move(m);
    this.redo = [];
    this.changed(r);
    return r;
  }

  undo(n = 1) {
    for (let i = 0; i < n && this.game.history().length; i++) this.redo.push(this.game.undo());
    this.changed(null);
  }

  reset(fen) {
    this.game = fen ? new Chess(fen) : new Chess();
    this.redo = [];
    this.changed(null);
  }

  set(key, value) { this[key] = value; this.emit("settings", { key, value }); }
}

export const store = new Store();
