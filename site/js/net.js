// The networks, as the rest of the page sees them: encode positions, evaluate them in the worker.
// Encoding mirrors pawn/board.py (encode_fen) exactly; move indices mirror uci_to_idx.

export const MODELS = {
  m1: { file: "models/m1.onnx", label: "1M", params: "981,889" },
  n9: { file: "models/n9.onnx", label: "9M", params: "8,661,747" },
};
// Where ONNX Runtime Web loads from. A host that blocks other origins can serve its own copy:
// set globalThis.ORT_BASE (relative to the page) before the app loads, and ORT_WASM_ONLY to skip WebGPU.
export const ORT_BASE = globalThis.ORT_BASE ? new URL(globalThis.ORT_BASE, location.href).href
  : "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
const WASM_ONLY = !!globalThis.ORT_WASM_ONLY;

const PIECES = "pnbrqk";

// chess.js square name -> index a1=0..h8=63
export const sqIndex = (s) => (s.charCodeAt(0) - 97) + 8 * (s.charCodeAt(1) - 49);
export const sqName = (i) => String.fromCharCode(97 + (i & 7)) + String.fromCharCode(49 + (i >> 3));

/** Encode a chess.js game: {boards: 64 piece ids, aux: [castle, ep], flip}. */
export function encode(game) {
  const flip = game.turn() === "b";
  const boards = new Array(64).fill(0);
  const grid = game.board(); // rank 8 first
  for (let r = 0; r < 8; r++) {
    for (let f = 0; f < 8; f++) {
      const p = grid[r][f];
      if (!p) continue;
      let sq = (7 - r) * 8 + f;
      if (flip) sq ^= 56;
      const mine = (p.color === "w") !== flip;
      boards[sq] = PIECES.indexOf(p.type) + 1 + (mine ? 0 : 6);
    }
  }
  const c = game.getCastlingRights(game.turn()), o = game.getCastlingRights(flip ? "w" : "b");
  const castle = (+c.k) | (+c.q << 1) | (+o.k << 2) | (+o.q << 3);
  // En passant counts only when a legal en-passant capture exists (python-chess writes the FEN that way).
  const epMove = game.moves({ verbose: true }).find((m) => m.flags.includes("e"));
  const ep = epMove ? epMove.to.charCodeAt(0) - 96 : 0;
  return { boards, aux: [castle, ep], flip };
}

/** Policy index of a chess.js move in the side-to-move frame. */
export function moveIndex(m, flip) {
  let f = sqIndex(m.from), t = sqIndex(m.to);
  if (flip) { f ^= 56; t ^= 56; }
  return f * 64 + t;
}

/** Legal moves the policy can express: under-promotions share the queen's slot and are dropped. */
export function legalMoves(game, flip) {
  return game.moves({ verbose: true })
    .filter((m) => !m.promotion || m.promotion === "q")
    .map((m) => ({ m, idx: moveIndex(m, flip) }));
}

class Net {
  constructor() {
    this.worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    this.pending = new Map();
    this.loading = new Map();
    this.backend = {};
    this.listeners = new Set();
    this.seq = 0;
    this.worker.onmessage = (e) => this.onMessage(e.data);
  }

  onMessage(m) {
    if (m.type === "progress") { for (const f of this.listeners) f(m); return; }
    if (m.type === "loaded") this.backend[m.name] = m.backend; // also sent when a model falls back to wasm
    const p = this.pending.get(m.id);
    if (!p) return;
    this.pending.delete(m.id);
    if (m.type === "error") p.reject(new Error(m.message));
    else p.resolve(m);
  }

  call(msg, transfer) {
    const id = ++this.seq;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ ...msg, id }, transfer || []);
    });
  }

  onProgress(f) { this.listeners.add(f); return () => this.listeners.delete(f); }

  load(name) {
    if (!this.loading.has(name)) {
      const url = new URL("../" + MODELS[name].file, import.meta.url).href;
      this.loading.set(name, this.call({ type: "load", name, url, ortBase: ORT_BASE, wasmOnly: WASM_ONLY }).then((m) => {
        this.backend[name] = m.backend;
        return m;
      }));
    }
    return this.loading.get(name);
  }

  /** Evaluate encoded positions: -> [{policy: Float32Array(4096), win, wdl: [w, d, l]}] (side to move's view). */
  async evaluate(name, encs) {
    const r = await this.run(name, encs, false);
    return encs.map((_, i) => ({
      policy: r.policy.subarray(i * 4096, (i + 1) * 4096),
      win: r.win[i],
      wdl: [r.wdl[i * 3], r.wdl[i * 3 + 1], r.wdl[i * 3 + 2]],
    }));
  }

  /** One position with the model's internals: layer policies (L x 4096), attention (L x H x 64 x 64),
   * piece relations (10 x 64 x 64, 0/1), all in the side-to-move frame. */
  async inspect(name, enc) {
    const r = await this.run(name, [enc], true);
    const [, L, H] = r.attn_dims;
    return { policy: r.policy, win: r.win[0], wdl: [...r.wdl], layerPolicy: r.layer_policy, attn: r.attn, rel: r.rel, L, H };
  }

  async run(name, encs, inspect) {
    await this.load(name);
    const n = encs.length;
    const boards = new BigInt64Array(n * 64), aux = new BigInt64Array(n * 2);
    encs.forEach((e, i) => {
      for (let k = 0; k < 64; k++) boards[i * 64 + k] = BigInt(e.boards[k]);
      aux[i * 2] = BigInt(e.aux[0]);
      aux[i * 2 + 1] = BigInt(e.aux[1]);
    });
    return this.call({ type: "run", name, boards, aux, n, inspect }, [boards.buffer, aux.buffer]);
  }
}

export const net = new Net();
