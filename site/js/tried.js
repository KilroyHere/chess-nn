// "What we tried": the pre-registered experiments on making the 9M-size network think before it moves.
// All arms: 13 x 256, 20M training positions, the same data and seed; Elo by protocol v2 (900 games against
// Stockfish 19 at 1900/2200/2500) with 95% intervals. Sources: experiments/diff20/RESULTS.md, experiments/n9/LEDGER.md.
const ROWS = [
  { name: "One pass (the baseline)", sub: "13 layers, no scratchpad", elo: 2367, lo: 2339, hi: 2395, base: true },
  { name: "Refinement", sub: "guesses 5 lines \u00d7 3 moves, rereads them, 3 times", elo: 2396, lo: 2368, hi: 2425 },
  { name: "Refinement + world model", sub: "also predicts the boards 1\u20133 moves ahead", elo: 2386, lo: 2358, hi: 2414 },
  { name: "Diffusion, first recipe", sub: "1 step", elo: 2276, lo: 2249, hi: 2303 },
  { name: "Diffusion, first recipe", sub: "8 denoising steps", elo: 2280, lo: 2253, hi: 2307 },
  { name: "Diffusion, fixed recipe", sub: "1 step: no answers shown in training", elo: 2325, lo: 2298, hi: 2353 },
  { name: "Diffusion, fixed recipe", sub: "8 steps, playing the scratchpad's move", elo: 2301, lo: 2274, hi: 2329 },
];
const MIN = 2230, MAX = 2440;

const el = document.getElementById("tried-chart");
if (el) {
  const base = ROWS.find((r) => r.base).elo;
  const x = (v) => ((v - MIN) / (MAX - MIN)) * 100;
  const ticks = [2250, 2300, 2350, 2400];
  el.innerHTML = `<div class="dp" role="img" aria-label="Elo of each approach with its 95% interval; the table below has the numbers.">
    <div class="dp-axis">${ticks.map((t) => `<span style="left:${x(t)}%">${t}</span>`).join("")}</div>
    ${ROWS.map((r, i) => {
      const d = r.elo - base, ds = r.base ? "baseline" : (d > 0 ? "+" : "\u2212") + Math.abs(d);
      return `<div class="dp-row${r.base ? " base" : ""}" tabindex="0" data-i="${i}">
        <div class="dp-l"><b>${r.name}</b><span>${r.sub}</span></div>
        <div class="dp-plot">
          ${ticks.map((t) => `<i class="dp-grid" style="left:${x(t)}%"></i>`).join("")}
          <i class="dp-ref" style="left:${x(base)}%"></i>
          <i class="dp-ci" style="left:${x(r.lo)}%;width:${x(r.hi) - x(r.lo)}%"></i>
          <i class="dp-dot" style="left:${x(r.elo)}%"></i>
          <span class="dp-tip" style="left:${x(r.elo)}%">${r.elo} Elo (95%: ${r.lo}\u2013${r.hi})</span>
        </div>
        <div class="dp-v"><b>${r.elo}</b><span>${ds}</span></div>
      </div>`;
    }).join("")}
  </div>
  <details class="dp-table"><summary>Show as a table</summary>
    <table><thead><tr><th>Approach</th><th>Setting</th><th>Elo</th><th>95% interval</th><th>vs one pass</th></tr></thead>
    <tbody>${ROWS.map((r) => `<tr><td>${r.name}</td><td>${r.sub}</td><td>${r.elo}</td><td>${r.lo}\u2013${r.hi}</td><td>${r.base ? "\u2013" : (r.elo - base > 0 ? "+" : "\u2212") + Math.abs(r.elo - base)}</td></tr>`).join("")}</tbody></table>
  </details>`;
}
