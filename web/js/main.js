// AlphaFour web UI: board, controls, and communication with the AI worker.
import { STRINGS, detectLang, saveLang } from "./i18n.js";

const ROWS = 6, COLS = 7, CELL = 100, R = 40;
const MODEL_URL = "models/alphafour.onnx";
const BOOK_URL = "book/book.af4b";

const state = {
  lang: detectLang(),
  moves: [],
  human: 1, // 1 = first player (red), 2 = second (yellow)
  opponent: "ai",
  timeMs: 1000,
  ready: false,
  busy: false,
  result: null, // {winner: 0|1|2, cells: [[r,c],...]}
  showAI: true,
  showSolver: false,
  lastInfo: null,
  solverScores: null,
};

const $ = (s) => document.querySelector(s);
const t = (k) => STRINGS[state.lang][k] ?? k;
const svg = $("#board");
const NS = "http://www.w3.org/2000/svg";

// ------------------------------------------------------------------ game logic
function grid(moves = state.moves) {
  const g = Array.from({ length: ROWS }, () => Array(COLS).fill(0));
  const h = Array(COLS).fill(0);
  moves.forEach((c, i) => { g[h[c]][c] = (i % 2) + 1; h[c]++; });
  return { g, h };
}

function winLine(g, r, c) {
  const p = g[r][c];
  for (const [dr, dc] of [[0, 1], [1, 0], [1, 1], [1, -1]]) {
    const cells = [[r, c]];
    for (const s of [-1, 1]) {
      let rr = r + s * dr, cc = c + s * dc;
      while (rr >= 0 && rr < ROWS && cc >= 0 && cc < COLS && g[rr][cc] === p) { cells.push([rr, cc]); rr += s * dr; cc += s * dc; }
    }
    if (cells.length >= 4) return cells;
  }
  return null;
}

function computeResult(moves) {
  if (!moves.length) return null;
  const { g, h } = grid(moves);
  const c = moves[moves.length - 1];
  const r = h[c] - 1;
  const line = winLine(g, r, c);
  if (line) return { winner: g[r][c], cells: line };
  if (moves.length === ROWS * COLS) return { winner: 0, cells: [] };
  return null;
}

const toMove = () => (state.moves.length % 2) + 1;
const canPlay = (c) => grid().h[c] < ROWS;
const movesStr = () => state.moves.join("");

// ------------------------------------------------------------------ rendering
function el(name, attrs = {}, parent = svg) {
  const e = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  parent.appendChild(e);
  return e;
}

function render(animateLast = false) {
  svg.innerHTML = "";
  el("rect", { x: 0, y: 20, width: 700, height: 600, rx: 24, class: "frame" });
  const { g } = grid();
  const winSet = new Set((state.result?.cells || []).map(([r, c]) => `${r},${c}`));
  const last = state.moves.length ? state.moves[state.moves.length - 1] : -1;
  const lastRow = last >= 0 ? grid().h[last] - 1 : -1;
  for (let r = 0; r < ROWS; r++) {
    for (let c = 0; c < COLS; c++) {
      const cx = c * CELL + CELL / 2, cy = 20 + (ROWS - 1 - r) * CELL + CELL / 2;
      el("circle", { cx, cy, r: R + 2, class: "hole" });
      if (g[r][c]) {
        const d = el("circle", { cx, cy, r: R, class: `disc ${g[r][c] === 1 ? "red" : "yellow"}${winSet.has(`${r},${c}`) ? " win" : ""}` });
        if (animateLast && c === last && r === lastRow) {
          d.style.transform = `translateY(${-(cy + 60)}px)`;
          requestAnimationFrame(() => requestAnimationFrame(() => (d.style.transform = "translateY(0)")));
        }
      }
    }
  }
  for (let c = 0; c < COLS; c++) {
    const hit = el("rect", { x: c * CELL, y: 0, width: CELL, height: 620, class: "col-hit", "data-col": c });
    hit.addEventListener("click", () => humanMove(c));
    hit.addEventListener("mouseenter", () => ghost(c));
    hit.addEventListener("mouseleave", () => ghost(-1));
  }
  renderStatus();
  renderAnalysis();
}

function ghost(c) {
  svg.querySelectorAll(".ghost").forEach((e) => e.remove());
  if (c < 0 || !isHumanTurn() || !canPlay(c)) return;
  const r = grid().h[c];
  const cx = c * CELL + CELL / 2, cy = 20 + (ROWS - 1 - r) * CELL + CELL / 2;
  const gh = el("circle", { cx, cy, r: R, class: `disc ghost ${state.human === 1 ? "red" : "yellow"}` });
  svg.insertBefore(gh, svg.querySelector(".col-hit"));
}

function renderStatus() {
  const s = $("#status");
  if (!state.ready) { s.textContent = t("loading"); return; }
  if (state.result) {
    const w = state.result.winner;
    s.textContent = w === 0 ? t("draw") : w === state.human ? t("youWin") : state.opponent === "perfect" ? t("perfectWins") : t("aiWins");
    return;
  }
  s.textContent = isHumanTurn() ? t("yourTurn") : state.opponent === "perfect" ? t("solverThinking") : t("thinking");
}

function renderAnalysis() {
  $("#ai-analysis").classList.toggle("hidden", !state.showAI);
  $("#solver-analysis").classList.toggle("hidden", !state.showSolver);
  const info = state.lastInfo;
  const bars = $("#visit-bars");
  bars.innerHTML = "";
  if (info) {
    const [w, d, l] = info.wdl;
    $(".wdl .w").style.width = `${100 * w}%`;
    $(".wdl .d").style.width = `${100 * d}%`;
    $(".wdl .l").style.width = `${100 * l}%`;
    const proven = info.proven >= -1 ? ` (${t("proven")})` : "";
    $("#wdl-text").textContent = `${t("win")} ${(100 * w).toFixed(0)}% · ${t("drawShort")} ${(100 * d).toFixed(0)}% · ${t("loss")} ${(100 * l).toFixed(0)}%${proven}`;
    const total = info.visits.reduce((a, b) => a + b, 0) || 1;
    const best = info.visits.indexOf(Math.max(...info.visits));
    info.visits.forEach((v, c) => {
      const b = document.createElement("div");
      b.style.height = `${Math.max(2, (70 * v) / total)}px`;
      if (c === best) b.className = "best";
      b.title = `${c + 1}: ${v}`;
      bars.appendChild(b);
    });
    $("#sim-count").textContent = info.sims ? `${Math.round(info.sims)} ${t("sims")}` : "";
  }
  const cells = $("#solver-cells");
  cells.innerHTML = "";
  if (state.showSolver && state.solverScores) {
    const plies = state.moves.length;
    state.solverScores.forEach((s) => {
      const d = document.createElement("div");
      if (s <= -1000) { d.textContent = s === -2000 ? t("unsolved") : "–"; }
      else if (s > 0) { d.className = "win"; d.textContent = `+${movesToEnd(s, plies)}`; d.title = `${t("solverWin")} ${movesToEnd(s, plies)} ${t("moves")}`; }
      else if (s < 0) { d.className = "loss"; d.textContent = `−${movesToEnd(s, plies)}`; d.title = `${t("solverLoss")} ${movesToEnd(s, plies)} ${t("moves")}`; }
      else { d.className = "draw"; d.textContent = "="; d.title = t("solverDraw"); }
      cells.appendChild(d);
    });
  }
}

// Pons score s (side to move): s > 0 → we win with our (22 - s)-th stone; s < 0 → the opponent
// wins with its (22 + s)-th stone. Return the number of moves (of the winner) until the win.
function movesToEnd(score, plies) {
  if (score > 0) return Math.max(1, 22 - score - Math.floor(plies / 2));
  return Math.max(1, 22 + score - Math.ceil(plies / 2));
}

function applyI18n() {
  document.documentElement.lang = state.lang;
  document.querySelectorAll("[data-i18n]").forEach((e) => (e.textContent = t(e.dataset.i18n)));
  document.querySelectorAll(".lang button").forEach((b) => b.classList.toggle("on", b.dataset.lang === state.lang));
  $("#blog-link").href = state.lang === "es" ? "blog/es.html" : "blog/";
  $("#backend").textContent = state.backend ? `${t("backend")}: ${state.backend}` : "";
  renderStatus();
  renderAnalysis();
}

function setSeg(id, value) {
  document.querySelectorAll(`#${id} button`).forEach((b) => b.classList.toggle("on", b.dataset.v === String(value)));
}

// ------------------------------------------------------------------ worker
const worker = new Worker(new URL("./ai-worker.js", import.meta.url), { type: "module" });
let pending = null; // {resolve, kinds}

function call(msg, kinds) {
  return new Promise((resolve) => { pending = { resolve, kinds }; worker.postMessage(msg); });
}

worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === "ready") {
    state.ready = true;
    state.backend = m.backend === "webgpu" ? "WebGPU" : "WebAssembly";
    applyI18n();
    render();
    maybeAI();
    refreshSolver();
    return;
  }
  if (m.type === "log") { console.log("[worker]", m.message); return; }
  if (m.type === "progress") { state.lastInfo = { ...m.info, sims: m.sims }; renderAnalysis(); return; }
  if (m.type === "solverProgress") { state.solverScores = m.scores; renderAnalysis(); return; }
  if (m.type === "error") { console.error(m.message); $("#status").textContent = m.message; }
  if (pending && (pending.kinds.includes(m.type) || m.type === "error")) {
    const p = pending; pending = null; p.resolve(m);
  }
};

worker.postMessage({ type: "init", modelUrl: new URL(MODEL_URL, location.href).href, bookUrl: new URL(BOOK_URL, location.href).href });

// ------------------------------------------------------------------ flow
const isHumanTurn = () => state.ready && !state.result && !state.busy && toMove() === state.human;

function play(col, animate = true) {
  state.moves.push(col);
  state.result = computeResult(state.moves);
  state.solverScores = null;
  render(animate);
}

async function humanMove(c) {
  if (!isHumanTurn() || !canPlay(c)) return;
  play(c);
  await maybeAI();
  refreshSolver();
}

async function maybeAI() {
  if (!state.ready || state.result || toMove() === state.human || state.busy) return;
  state.busy = true;
  renderStatus();
  const moves = movesStr();
  let m;
  if (state.opponent === "perfect") m = await call({ type: "solve", moves, timeMs: 10000 }, ["move"]);
  else m = await call({ type: "think", moves, timeMs: state.timeMs }, ["move"]);
  state.busy = false;
  if (m.type === "move" && movesStr() === moves) {
    if (m.info) state.lastInfo = { ...m.info, sims: m.sims };
    play(m.col);
  } else render();
}

async function refreshSolver() {
  if (!state.showSolver || !state.ready || state.result || state.busy) return;
  const moves = movesStr();
  const m = await call({ type: "analyze", moves, timeMs: 15000 }, ["solverScores"]);
  if (m.type === "solverScores" && m.moves === movesStr()) { state.solverScores = m.scores; renderAnalysis(); }
}

function newGame() {
  if (state.busy) worker.postMessage({ type: "cancel" });
  state.busy = false;
  state.moves = [];
  state.result = null;
  state.lastInfo = null;
  state.solverScores = null;
  render();
  maybeAI().then(refreshSolver);
}

function undo() {
  if (state.busy || !state.moves.length) return;
  // undo back to the human's turn
  do { state.moves.pop(); } while (state.moves.length && toMove() !== state.human);
  state.result = computeResult(state.moves);
  state.solverScores = null;
  render();
  refreshSolver();
}

// ------------------------------------------------------------------ controls
document.querySelectorAll(".lang button").forEach((b) => b.addEventListener("click", () => { state.lang = b.dataset.lang; saveLang(state.lang); applyI18n(); }));
document.querySelectorAll("#side button").forEach((b) => b.addEventListener("click", () => { state.human = b.dataset.v === "first" ? 1 : 2; setSeg("side", b.dataset.v); newGame(); }));
document.querySelectorAll("#opp button").forEach((b) => b.addEventListener("click", () => {
  state.opponent = b.dataset.v; setSeg("opp", b.dataset.v);
  $("#strength-field").classList.toggle("hidden", state.opponent === "perfect");
  newGame();
}));
document.querySelectorAll("#strength button").forEach((b) => b.addEventListener("click", () => { state.timeMs = Number(b.dataset.v); setSeg("strength", b.dataset.v); }));
$("#new-game").addEventListener("click", newGame);
$("#undo").addEventListener("click", undo);
$("#show-ai").addEventListener("change", (e) => { state.showAI = e.target.checked; renderAnalysis(); });
$("#show-solver").addEventListener("change", (e) => { state.showSolver = e.target.checked; renderAnalysis(); refreshSolver(); });

setSeg("side", "first");
setSeg("opp", "ai");
setSeg("strength", "1000");
applyI18n();
render();
