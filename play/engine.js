// Pawn forward pass in plain JavaScript (one position at a time, float32).
// Mirrors pt/model.py: 64 square tokens, QK-norm attention with GAB + 2D relative bias, SwiGLU MLP,
// bilinear from/to policy (4096 logits) and value head. Weights come as float16 + a JSON manifest.
(function (root) {
  function f16(buf) {
    const h = new Uint16Array(buf), out = new Float32Array(h.length);
    for (let i = 0; i < h.length; i++) {
      const x = h[i], s = x & 0x8000 ? -1 : 1, e = (x >> 10) & 31, m = x & 1023;
      out[i] = e === 0 ? s * m * 5.960464477539063e-8 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
    }
    return out;
  }
  function erf(x) {
    const s = Math.sign(x); x = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * x);
    return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x));
  }
  const gelu = x => 0.5 * x * (1 + erf(x / Math.SQRT2));
  // y[n,o] = x[n,i] W[o,i] + b[o]
  function linear(x, n, din, W, b, dout) {
    const y = new Float32Array(n * dout);
    for (let r = 0; r < n; r++) {
      const xo = r * din, yo = r * dout;
      for (let o = 0; o < dout; o++) {
        let s = b ? b[o] : 0; const wo = o * din;
        for (let i = 0; i < din; i++) s += x[xo + i] * W[wo + i];
        y[yo + o] = s;
      }
    }
    return y;
  }
  function rms(x, n, d, w) {
    const y = new Float32Array(n * d);
    for (let r = 0; r < n; r++) {
      let s = 0; for (let i = 0; i < d; i++) s += x[r * d + i] ** 2;
      const k = 1 / Math.sqrt(s / d + 1e-5);
      for (let i = 0; i < d; i++) y[r * d + i] = x[r * d + i] * k * w[i];
    }
    return y;
  }
  function layer(x, n, d, w, b) {
    for (let r = 0; r < n; r++) {
      let m = 0, v = 0;
      for (let i = 0; i < d; i++) m += x[r * d + i]; m /= d;
      for (let i = 0; i < d; i++) v += (x[r * d + i] - m) ** 2; v /= d;
      const k = 1 / Math.sqrt(v + 1e-5);
      for (let i = 0; i < d; i++) x[r * d + i] = (x[r * d + i] - m) * k * w[i] + b[i];
    }
    return x;
  }
  const REL = new Int32Array(4096);
  for (let i = 0; i < 64; i++) for (let j = 0; j < 64; j++)
    REL[i * 64 + j] = ((j >> 3) - (i >> 3) + 7) * 15 + ((j & 7) - (i & 7) + 7);

  function Model(manifest, buf) {
    const all = f16(buf), c = manifest.config, W = {};
    for (const [k, [off, shape]] of Object.entries(manifest.tensors)) W[k] = all.subarray(off, off + shape.reduce((a, b) => a * b, 1));
    this.c = c; this.W = W;
  }
  Model.prototype.forward = function (board, castle, ep) {
    const { c, W } = this, D = c.dim, H = c.heads, hd = D / H, T = 64;
    let x = new Float32Array(T * D);
    for (let t = 0; t < T; t++) for (let i = 0; i < D; i++)
      x[t * D + i] = W["piece.weight"][board[t] * D + i] + W["square"][t * D + i] + W["castle.weight"][castle * D + i] + W["ep.weight"][ep * D + i];
    const hid = Math.floor(c.mlp_mult * D), sc = 1 / Math.sqrt(hd);
    for (let l = 0; l < c.layers; l++) {
      const p = "blocks." + l + ".";
      const y = rms(x, T, D, W[p + "n1.weight"]);
      const qkv = linear(y, T, D, W[p + "qkv.weight"], null, 3 * D);
      const q = new Float32Array(T * D), k = new Float32Array(T * D), v = new Float32Array(T * D);
      for (let t = 0; t < T; t++) for (let h = 0; h < H; h++) {
        let sq = 0, sk = 0;
        for (let i = 0; i < hd; i++) { sq += qkv[t * 3 * D + h * hd + i] ** 2; sk += qkv[t * 3 * D + D + h * hd + i] ** 2; }
        const kq = 1 / Math.sqrt(sq / hd + 1e-5), kk = 1 / Math.sqrt(sk / hd + 1e-5);
        for (let i = 0; i < hd; i++) {
          const o = (h * T + t) * hd + i;
          q[o] = qkv[t * 3 * D + h * hd + i] * kq * W[p + "qn.weight"][i];
          k[o] = qkv[t * 3 * D + D + h * hd + i] * kk * W[p + "kn.weight"][i];
          v[o] = qkv[t * 3 * D + 2 * D + h * hd + i];
        }
      }
      const bias = new Float32Array(H * 4096);
      if (c.gab) {
        const pool = c.gab_pool, chunk = D / pool, z = new Float32Array(T * pool);
        for (let t = 0; t < T; t++) for (let g = 0; g < pool; g++) {
          let s = 0; for (let i = 0; i < chunk; i++) s += y[t * D + g * chunk + i]; z[t * pool + g] = s / chunk;
        }
        let a = linear(z, 1, T * pool, W[p + "gab.compress.weight"], W[p + "gab.compress.bias"], c.gab_hidden).map(gelu);
        a = layer(a, 1, c.gab_hidden, W[p + "gab.norm1.weight"], W[p + "gab.norm1.bias"]);
        let m = linear(a, 1, c.gab_hidden, W[p + "gab.mix.weight"], W[p + "gab.mix.bias"], H * c.gab_templates).map(gelu);
        m = layer(m, H, c.gab_templates, W[p + "gab.norm2.weight"], W[p + "gab.norm2.bias"]);
        bias.set(linear(m, H, c.gab_templates, W["templates.weight"], W["templates.bias"], 4096));
      }
      if (c.rel_bias) {
        const R = W[p + "rel"];
        for (let h = 0; h < H; h++) for (let e = 0; e < 4096; e++) bias[h * 4096 + e] += R[h * 225 + REL[e]];
      }
      const att = new Float32Array(T * D), s = new Float32Array(T);
      for (let h = 0; h < H; h++) for (let i = 0; i < T; i++) {
        let mx = -Infinity;
        for (let j = 0; j < T; j++) {
          let d = 0; for (let e = 0; e < hd; e++) d += q[(h * T + i) * hd + e] * k[(h * T + j) * hd + e];
          s[j] = d * sc + bias[h * 4096 + i * 64 + j]; if (s[j] > mx) mx = s[j];
        }
        let z = 0; for (let j = 0; j < T; j++) { s[j] = Math.exp(s[j] - mx); z += s[j]; }
        for (let e = 0; e < hd; e++) {
          let acc = 0; for (let j = 0; j < T; j++) acc += s[j] * v[(h * T + j) * hd + e];
          att[i * D + h * hd + e] = acc / z;
        }
      }
      const pr = linear(att, T, D, W[p + "proj.weight"], null, D);
      for (let i = 0; i < x.length; i++) x[i] += pr[i];
      const u = linear(rms(x, T, D, W[p + "n2.weight"]), T, D, W[p + "up.weight"], null, 2 * hid);
      const g = new Float32Array(T * hid);
      for (let t = 0; t < T; t++) for (let i = 0; i < hid; i++) {
        const a = u[t * 2 * hid + i]; g[t * hid + i] = a / (1 + Math.exp(-a)) * u[t * 2 * hid + hid + i];
      }
      const dn = linear(g, T, hid, W[p + "down.weight"], null, D);
      for (let i = 0; i < x.length; i++) x[i] += dn[i];
    }
    x = rms(x, T, D, W["norm.weight"]);
    const P = c.policy_dim, pq = linear(x, T, D, W["pq.weight"], W["pq.bias"], P), pk = linear(x, T, D, W["pk.weight"], W["pk.bias"], P);
    const pol = new Float32Array(4096), ps = 1 / Math.sqrt(P);
    for (let f = 0; f < 64; f++) for (let t = 0; t < 64; t++) {
      let d = 0; for (let i = 0; i < P; i++) d += pq[f * P + i] * pk[t * P + i]; pol[f * 64 + t] = d * ps;
    }
    const v1 = linear(x, T, D, W["v1.weight"], W["v1.bias"], c.value_dim).map(gelu);
    const v2 = linear(v1, 1, T * c.value_dim, W["v2.weight"], W["v2.bias"], 64).map(gelu);
    const val = linear(v2, 1, 64, W["v3.weight"], W["v3.bias"], 1)[0];
    return { pol, value: 1 / (1 + Math.exp(-val)) };
  };

  // FEN -> side-to-move view (pawn/board.py encode_fen)
  const PIECES = "PNBRQK";
  function encode(fen) {
    const [place, stm, cas, ep] = fen.split(" "), flip = stm === "b", board = new Int32Array(64);
    let rank = 7, file = 0;
    for (const ch of place) {
      if (ch === "/") { rank--; file = 0; }
      else if (ch >= "1" && ch <= "8") file += +ch;
      else {
        const white = ch === ch.toUpperCase(), mine = white !== flip, idx = PIECES.indexOf(ch.toUpperCase());
        let sq = rank * 8 + file; if (flip) sq ^= 56;
        board[sq] = mine ? idx + 1 : idx + 7; file++;
      }
    }
    let c = 0;
    if (cas !== "-") {
      const [ok, oq, pk, pq] = flip ? ["k", "q", "K", "Q"] : ["K", "Q", "k", "q"];
      c = (cas.includes(ok) ? 1 : 0) | (cas.includes(oq) ? 2 : 0) | (cas.includes(pk) ? 4 : 0) | (cas.includes(pq) ? 8 : 0);
    }
    return { board, castle: c, ep: ep === "-" ? 0 : ep.charCodeAt(0) - 96, flip };
  }
  function moveIndex(from, to, flip) {
    let f = from.charCodeAt(0) - 97 + 8 * (from.charCodeAt(1) - 49), t = to.charCodeAt(0) - 97 + 8 * (to.charCodeAt(1) - 49);
    if (flip) { f ^= 56; t ^= 56; }
    return f * 64 + t;
  }
  root.Pawn = { Model, encode, moveIndex };
})(typeof window !== "undefined" ? window : globalThis);
