// Runs the networks off the main thread with ONNX Runtime Web (WebGPU when available, else WebAssembly).
// Messages in:  {type:"load", id, name, url, ortBase, wasmOnly}  {type:"run", id, name, boards:BigInt64Array, aux:BigInt64Array, n, inspect}
// Messages out: {type:"progress", name, loaded, total}  {type:"loaded", id, name, backend}  {type:"result", id, policy, win, wdl, ...}
//               {type:"error", id, message}
// Calls are queued and run one at a time: a session refuses a second run while one is in flight.

let ort = null;
const sessions = {}; // name -> {s, backend, bytes}
let gpu = !!self.navigator.gpu;

async function getOrt(base) {
  if (ort) return ort;
  // The WebGPU build also carries the WebAssembly backend; without WebGPU the smaller wasm-only build is enough.
  ort = await import(base + (gpu ? "ort.webgpu.min.mjs" : "ort.wasm.min.mjs"));
  ort.env.wasm.wasmPaths = base;
  // Threads need cross-origin isolation, which static hosting (GitHub Pages) does not give.
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, self.navigator.hardwareConcurrency || 1) : 1;
  return ort;
}

async function fetchBytes(name, url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = +res.headers.get("Content-Length") || 0;
  const reader = res.body.getReader();
  const parts = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    loaded += value.length;
    postMessage({ type: "progress", name, loaded, total });
  }
  const out = new Uint8Array(loaded);
  let off = 0;
  for (const p of parts) { out.set(p, off); off += p.length; }
  return out;
}

const PLAY = ["policy", "win", "wdl"];
const ALL = ["policy", "win", "wdl", "layer_policy", "attn", "rel"];

const warmup = (o, s) => s.run({ boards: new o.Tensor("int64", new BigInt64Array(64), [1, 64]), aux: new o.Tensor("int64", new BigInt64Array(2), [1, 2]) }, ALL);

async function makeSession(o, bytes, ep) {
  const s = await o.InferenceSession.create(bytes, { executionProviders: [ep] });
  await warmup(o, s); // also proves every output works on this backend
  return s;
}

async function timeRuns(o, s) {
  const feeds = { boards: new o.Tensor("int64", new BigInt64Array(64), [1, 64]), aux: new o.Tensor("int64", new BigInt64Array(2), [1, 2]) };
  const t = performance.now();
  for (let i = 0; i < 3; i++) await s.run(feeds, PLAY);
  return performance.now() - t;
}

async function load({ id, name, ortBase, wasmOnly }, download) {
  if (wasmOnly) gpu = false;
  const o = await getOrt(ortBase);
  const bytes = await download;
  let s = await makeSession(o, bytes, "wasm"), backend = "wasm";
  if (gpu) {
    // For one small position at a time WebGPU is not always faster than WebAssembly: time both, keep the faster.
    try {
      const g = await makeSession(o, bytes, "webgpu");
      if (await timeRuns(o, g) < await timeRuns(o, s)) { s = g; backend = "webgpu"; }
    } catch (e) { /* no usable WebGPU: stay on WebAssembly */ }
  }
  sessions[name] = { s, backend, bytes };
  postMessage({ type: "loaded", id, name, backend });
}

async function runOnce(entry, feeds, names) {
  return entry.s.run(feeds, names);
}

// inspect: also return every layer's policy, the attention maps and the piece relations.
async function run({ id, name, boards, aux, n, inspect }) {
  const e = sessions[name];
  const names = inspect ? ALL : PLAY;
  const feeds = { boards: new ort.Tensor("int64", boards, [n, 64]), aux: new ort.Tensor("int64", aux, [n, 2]) };
  let out;
  try {
    out = await runOnce(e, feeds, names);
  } catch (err) {
    if (e.backend !== "webgpu") throw err;
    // WebGPU failed on this device: carry on with WebAssembly for this model.
    e.s = await makeSession(ort, e.bytes, "wasm");
    e.backend = "wasm";
    postMessage({ type: "loaded", id: 0, name, backend: "wasm" });
    out = await runOnce(e, feeds, names);
  }
  // Copies, so the transferred buffers never belong to the runtime.
  const msg = { type: "result", id }, bufs = [];
  for (const k of names) { msg[k] = out[k].data.slice(); msg[k + "_dims"] = out[k].dims; bufs.push(msg[k].buffer); }
  postMessage(msg, bufs);
}

let queue = Promise.resolve();
onmessage = (e) => {
  const m = e.data;
  // Downloads start at once; creating sessions and running them waits its turn.
  const download = m.type === "load" ? fetchBytes(m.name, m.url) : null;
  if (download) download.catch(() => {});
  queue = queue.then(async () => {
    try {
      if (m.type === "load") await load(m, download);
      else if (m.type === "run") await run(m);
    } catch (err) {
      postMessage({ type: "error", id: m.id, message: String(err && err.message || err) });
    }
  });
};
