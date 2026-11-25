// Web Worker: MCTS in Rust/WebAssembly + network in ONNX Runtime Web (+ exact solver).
import init, { WasmSearcher, WasmSolver } from "../engine/alphafour_wasm.js";

const ORT_VERSION = "1.31.1";
const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

let ort = null;
let session = null;
let backend = "none";
let searcher = null;
let solver = null;
let curMoves = null; // moves string the searcher tree corresponds to
let leaves = 16;
let cancelToken = 0;

const post = (m) => self.postMessage(m);

const log = (m) => post({ type: "log", message: m });

async function setup(msg) {
  await init();
  log("wasm engine loaded");
  ort = await import(`${ORT_BASE}ort.all.min.mjs`);
  log("onnxruntime-web loaded");
  ort.env.wasm.wasmPaths = ORT_BASE;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const model = await (await fetch(msg.modelUrl)).arrayBuffer();
  const tries = [];
  if (msg.allowWebGPU !== false && self.navigator && self.navigator.gpu) tries.push("webgpu");
  tries.push("wasm");
  for (const ep of tries) {
    try {
      log(`creating session (${ep})`);
      if (ep === "webgpu") {
        const adapter = await Promise.race([self.navigator.gpu.requestAdapter(), new Promise((r) => setTimeout(() => r(null), 3000))]);
        if (!adapter) throw new Error("no WebGPU adapter");
      }
      session = await ort.InferenceSession.create(model, { executionProviders: [ep], graphOptimizationLevel: "all" });
      backend = ep;
      break;
    } catch (e) {
      console.warn("execution provider failed", ep, e);
    }
  }
  if (!session) throw new Error("could not create an ONNX Runtime session");
  leaves = backend === "webgpu" ? 48 : 12;
  searcher = new WasmSearcher(msg.cInit ?? 2.0, msg.fpu ?? 0.25, true, true, 1);
  solver = new WasmSolver(22);
  if (msg.bookUrl) {
    try {
      const r = await fetch(msg.bookUrl);
      if (r.ok) solver.load_book(new Uint8Array(await r.arrayBuffer()));
    } catch (_) {}
  }
  // warm-up
  await evaluate(new Float32Array(5 * 42), 1);
  post({ type: "ready", backend });
}

async function evaluate(planes, n) {
  const t = new ort.Tensor("float32", planes, [n, 5, 6, 7]);
  const out = await session.run({ planes: t });
  return out.out.data;
}

function syncTree(moves) {
  if (curMoves !== null && moves.startsWith(curMoves)) {
    for (const ch of moves.slice(curMoves.length)) searcher.play(Number(ch));
  } else {
    searcher.set_moves(moves);
  }
  curMoves = moves;
}

function readInfo() {
  const v = searcher.info();
  return {
    visits: Array.from(v.slice(0, 7)),
    q: Array.from(v.slice(7, 14)),
    prior: Array.from(v.slice(14, 21)),
    wdl: Array.from(v.slice(21, 24)),
    proven: v[24],
    rootN: v[25],
    movesLeft: v[26],
  };
}

async function think(msg) {
  const token = ++cancelToken;
  syncTree(msg.moves);
  const deadline = performance.now() + msg.timeMs;
  searcher.begin(msg.maxVisits || 100000);
  let lastPost = 0;
  while (!searcher.done() && performance.now() < deadline) {
    const n = searcher.gather(leaves);
    if (n > 0) {
      const rows = await evaluate(searcher.planes(), n);
      if (token !== cancelToken) return;
      searcher.apply(rows);
    }
    const now = performance.now();
    if (now - lastPost > 120) {
      post({ type: "progress", info: readInfo(), sims: searcher.sims() });
      lastPost = now;
    }
  }
  if (token !== cancelToken) return;
  const info = readInfo();
  const col = searcher.best_move(0);
  post({ type: "move", col, info, sims: searcher.sims(), source: "ai" });
}

function bestFromScores(scores) {
  const order = [3, 2, 4, 1, 5, 0, 6];
  let best = -1, bs = -9999;
  for (const c of order) {
    const s = scores[c];
    if (s > -1000 && s > bs) { bs = s; best = c; }
  }
  return best;
}

async function solve(msg, playIt) {
  const token = ++cancelToken;
  const deadline = performance.now() + (msg.timeMs ?? 8000);
  let scores = solver.analyze(msg.moves, false, 2e6);
  while (scores.some((s) => s === -2000) && performance.now() < deadline) {
    await new Promise((r) => setTimeout(r, 0)); // let cancel messages through
    if (token !== cancelToken) return;
    post({ type: "solverProgress", scores: Array.from(scores) });
    scores = solver.analyze(msg.moves, false, 4e6);
  }
  if (token !== cancelToken) return;
  scores = Array.from(scores);
  post({ type: "solverScores", scores, complete: !scores.some((s) => s === -2000), moves: msg.moves });
  if (playIt) {
    const col = bestFromScores(scores);
    if (col >= 0 && !scores.some((s) => s === -2000)) {
      post({ type: "move", col, scores, source: "solver" });
    } else {
      // unsolved in time: fall back to the neural network for this move
      await think({ ...msg, timeMs: 1000 });
    }
  }
}

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === "init") await setup(msg);
    else if (msg.type === "think") await think(msg);
    else if (msg.type === "solve") await solve(msg, true);
    else if (msg.type === "analyze") await solve(msg, false);
    else if (msg.type === "cancel") cancelToken++;
  } catch (err) {
    post({ type: "error", message: String(err && err.message ? err.message : err) });
  }
};
