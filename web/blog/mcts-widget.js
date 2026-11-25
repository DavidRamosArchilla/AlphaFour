// Interactive MCTS explorer for the blog: Rust/WASM search + the AlphaFour network (ONNX, WASM backend).
import init, { WasmSearcher } from "../engine/alphafour_wasm.js";

const ORT_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const T = {
  en: { load: "Loading network…", ready: "Ready. Run some simulations.", col: "Column", visits: "Visits N", q: "Value Q", p: "Prior P", best: "most visited", sims: "simulations", reset: "Reset", run: "Run", wdl: "Root evaluation (side to move): win {w}% · draw {d}% · loss {l}%", proven: " — proven by search", click: "Click a column on the board to play a move and explore another position." },
  es: { load: "Cargando la red…", ready: "Listo. Ejecuta algunas simulaciones.", col: "Columna", visits: "Visitas N", q: "Valor Q", p: "Prior P", best: "más visitada", sims: "simulaciones", reset: "Reiniciar", run: "Ejecutar", wdl: "Evaluación de la raíz (quien mueve): victoria {w}% · empate {d}% · derrota {l}%", proven: " — demostrado por la búsqueda", click: "Haz clic en una columna del tablero para jugar y explorar otra posición." },
};

export async function mountMctsWidget(el, lang = "en", presetMoves = "3323") {
  const t = T[lang];
  el.innerHTML = `<div class="row"><svg class="mini" viewBox="0 0 700 600"></svg><div style="flex:1;min-width:260px">
    <div class="muted status">${t.load}</div>
    <div style="margin:8px 0">${[1, 10, 100, 1000].map((k) => `<button data-k="${k}" class="${k === 10 ? "primary" : ""}">+${k}</button>`).join("")} <button data-reset>${t.reset}</button></div>
    <table><thead><tr><th>${t.col}</th><th>${t.visits}</th><th></th><th>${t.q}</th><th>${t.p}</th></tr></thead><tbody></tbody></table>
    <div class="muted wdl"></div><div class="muted">${t.click}</div></div></div>`;
  const svg = el.querySelector("svg"), status = el.querySelector(".status"), tbody = el.querySelector("tbody");
  await init();
  const ort = await import(`${ORT_BASE}ort.wasm.min.mjs`);
  ort.env.wasm.wasmPaths = ORT_BASE;
  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(new URL("../models/alphafour.onnx", import.meta.url).href, { executionProviders: ["wasm"] });
  let moves = presetMoves;
  let s = new WasmSearcher(2.0, 0.25, true, true, 1);
  s.set_moves(moves);
  let busy = false;

  function draw() {
    svg.innerHTML = `<rect x="0" y="0" width="700" height="600" rx="22" fill="var(--board)"/>`;
    const h = Array(7).fill(0), g = Array.from({ length: 6 }, () => Array(7).fill(0));
    [...moves].forEach((ch, i) => { const c = +ch; g[h[c]][c] = (i % 2) + 1; h[c]++; });
    for (let r = 0; r < 6; r++) for (let c = 0; c < 7; c++) {
      const fill = g[r][c] === 1 ? "var(--red)" : g[r][c] === 2 ? "var(--yellow)" : "var(--bg)";
      svg.insertAdjacentHTML("beforeend", `<circle cx="${c * 100 + 50}" cy="${(5 - r) * 100 + 50}" r="40" fill="${fill}"/>`);
    }
    for (let c = 0; c < 7; c++) {
      const hit = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      Object.entries({ x: c * 100, y: 0, width: 100, height: 600, fill: "transparent", style: "cursor:pointer" }).forEach(([k, v]) => hit.setAttribute(k, v));
      hit.addEventListener("click", () => { if (busy || h[c] >= 6) return; moves += String(c); s = new WasmSearcher(2.0, 0.25, true, true, 1); if (!s.set_moves(moves)) { moves = moves.slice(0, -1); s.set_moves(moves); } draw(); table(); });
      svg.appendChild(hit);
    }
  }

  function table() {
    const v = s.info();
    const visits = Array.from(v.slice(0, 7)), q = Array.from(v.slice(7, 14)), p = Array.from(v.slice(14, 21));
    const total = visits.reduce((a, b) => a + b, 0) || 1, best = visits.indexOf(Math.max(...visits));
    tbody.innerHTML = visits.map((n, c) => `<tr${c === best && n > 0 ? ' style="font-weight:700"' : ""}><td>${c + 1}${c === best && n > 0 ? ` <span class="pill">${t.best}</span>` : ""}</td><td class="num">${n}</td><td style="width:30%"><div class="bar" style="width:${(100 * n) / total}%"></div></td><td class="num">${Number.isNaN(q[c]) ? "–" : q[c].toFixed(2)}</td><td class="num">${(p[c] * 100).toFixed(0)}%</td></tr>`).join("");
    const [w, d, l] = [v[21], v[22], v[23]].map((x) => (100 * x).toFixed(0));
    el.querySelector(".wdl").textContent = v[25] > 0 ? t.wdl.replace("{w}", w).replace("{d}", d).replace("{l}", l) + (v[24] >= -1 ? t.proven : "") + ` · ${v[25]} ${t.sims}` : "";
  }

  async function run(k) {
    if (busy) return;
    busy = true;
    const target = s.info()[25] + k;
    s.begin(target);
    while (!s.done()) {
      const n = s.gather(k >= 100 ? 8 : 1);
      if (n > 0) {
        const out = await session.run({ planes: new ort.Tensor("float32", s.planes(), [n, 5, 6, 7]) });
        s.apply(out.out.data);
      }
    }
    busy = false;
    table();
  }

  el.querySelectorAll("button[data-k]").forEach((b) => b.addEventListener("click", () => run(+b.dataset.k)));
  el.querySelector("button[data-reset]").addEventListener("click", () => { moves = presetMoves; s = new WasmSearcher(2.0, 0.25, true, true, 1); s.set_moves(moves); draw(); table(); });
  draw();
  table();
  status.textContent = t.ready;
}
