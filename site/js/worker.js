// Runs the networks off the main thread with ONNX Runtime Web (WebGPU when available, else WebAssembly).
// Messages in:  {type:"load", id, name, url, ortBase, wasmOnly}  {type:"run", id, name, boards:BigInt64Array, aux:BigInt64Array, n}
// Messages out: {type:"progress", name, loaded, total}  {type:"loaded", id, name, backend}  {type:"result", id, policy, win, wdl}
//               {type:"error", id, message}

let ort = null;
const sessions = {};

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

async function load({ id, name, url, ortBase, wasmOnly }) {
  if (wasmOnly) gpu = false;
  const o = await getOrt(ortBase);
  const bytes = await fetchBytes(name, url);
  let backend = "wasm";
  let s = null;
  if (gpu) {
    try {
      s = await o.InferenceSession.create(bytes, { executionProviders: ["webgpu"] });
      backend = "webgpu";
    } catch (e) { s = null; }
  }
  if (!s) s = await o.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  // One silent run (empty board) so the first real move does not pay for warm-up.
  await s.run({ boards: new o.Tensor("int64", new BigInt64Array(64), [1, 64]), aux: new o.Tensor("int64", new BigInt64Array(2), [1, 2]) });
  sessions[name] = s;
  postMessage({ type: "loaded", id, name, backend });
}

async function run({ id, name, boards, aux, n }) {
  const s = sessions[name];
  const out = await s.run({
    boards: new ort.Tensor("int64", boards, [n, 64]),
    aux: new ort.Tensor("int64", aux, [n, 2]),
  });
  // Copies, so the transferred buffers never belong to the runtime.
  const policy = out.policy.data.slice(), win = out.win.data.slice(), wdl = out.wdl.data.slice();
  postMessage({ type: "result", id, policy, win, wdl }, [policy.buffer, win.buffer, wdl.buffer]);
}

onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === "load") await load(m);
    else if (m.type === "run") await run(m);
  } catch (err) {
    postMessage({ type: "error", id: m.id, message: String(err && err.message || err) });
  }
};
