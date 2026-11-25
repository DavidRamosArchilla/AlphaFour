//! WebAssembly bindings for the static web app: MCTS searcher (network evaluated in JS with
//! onnxruntime-web) and the exact solver (optional "perfect" mode / hints).

use alphafour_core::batch::{Searcher, NN_OUT};
use alphafour_core::board::{Board, NUM_PLANES, SIZE, WIDTH};
use alphafour_core::mcts::SearchParams;
use alphafour_core::solver::{Book, Solver, TransTable};
use std::sync::Arc;
use wasm_bindgen::prelude::*;

fn board_from(moves: &str) -> Option<Board> {
    Board::from_moves(moves, 0).ok()
}

#[wasm_bindgen]
pub struct WasmSearcher {
    inner: Searcher,
    buf: Vec<i64>,
    planes: Vec<f32>,
    n: usize,
}

#[wasm_bindgen]
impl WasmSearcher {
    /// c_init: PUCT constant; tactics / solver_bounds: exact rule-based search aids.
    #[wasm_bindgen(constructor)]
    pub fn new(c_init: f32, fpu_reduction: f32, tactics: bool, solver_bounds: bool, seed: u32) -> WasmSearcher {
        let p = SearchParams { c_init, fpu_reduction, tactics, solver_bounds, tree_reuse: true, ..SearchParams::for_play(800) };
        WasmSearcher { inner: Searcher::new(p, seed as u64), buf: vec![0; 2 * 256], planes: Vec::new(), n: 0 }
    }

    /// Reset to the position after `moves` (zero-based column digits). Returns false if invalid.
    pub fn set_moves(&mut self, moves: &str) -> bool {
        match board_from(moves) {
            Some(b) => {
                self.inner.set_board(b);
                true
            }
            None => false,
        }
    }

    /// Play a move at the root, reusing the subtree.
    pub fn play(&mut self, col: usize) -> bool {
        let b = self.inner.board();
        if col >= WIDTH || !b.can_play(col) || b.is_terminal() {
            return false;
        }
        self.inner.play(col);
        true
    }

    pub fn begin(&mut self, visits: u32) {
        self.inner.begin(visits);
    }

    pub fn done(&self) -> bool {
        self.inner.done()
    }

    /// Collect up to `max_leaves` leaves; their network input planes are then available from
    /// `planes()` as a flat Float32Array [n, 5, 6, 7]. Returns n.
    pub fn gather(&mut self, max_leaves: usize) -> usize {
        let m = max_leaves.min(256);
        let n = self.inner.gather(m, &mut self.buf);
        self.planes.resize(n * NUM_PLANES * SIZE, 0.0);
        for i in 0..n {
            let b = Board::from_parts(self.buf[2 * i] as u64, self.buf[2 * i + 1] as u64);
            b.encode_planes(&mut self.planes[i * NUM_PLANES * SIZE..(i + 1) * NUM_PLANES * SIZE]);
        }
        self.n = n;
        n
    }

    pub fn planes(&self) -> Vec<f32> {
        self.planes.clone()
    }

    /// Network outputs for the gathered leaves: flat [n, 11] (7 logits, W/D/L, plies left).
    pub fn apply(&mut self, rows: &[f32]) {
        if rows.len() >= self.n * NN_OUT {
            self.inner.apply(rows);
        }
        self.n = 0;
    }

    /// [visits×7, q×7 (side to move, NaN unvisited), prior×7, W, D, L, proven, root_n, plies_left].
    pub fn info(&self) -> Vec<f32> {
        let i = self.inner.info();
        let mut v = Vec::with_capacity(27);
        v.extend(i.visits.iter().map(|&x| x as f32));
        v.extend_from_slice(&i.q);
        v.extend_from_slice(&i.prior);
        v.extend_from_slice(&i.wdl);
        v.push(i.proven as f32);
        v.push(i.root_n as f32);
        v.push(i.moves_left);
        v
    }

    pub fn best_move(&mut self, temperature: f32) -> usize {
        self.inner.best_move(temperature)
    }

    pub fn sims(&self) -> f64 {
        self.inner.sims as f64
    }
}

#[wasm_bindgen]
pub struct WasmSolver {
    tt: Arc<TransTable>,
    book: Option<Arc<Book>>,
}

#[wasm_bindgen]
impl WasmSolver {
    #[wasm_bindgen(constructor)]
    pub fn new(tt_log2: u32) -> WasmSolver {
        WasmSolver { tt: Arc::new(TransTable::new(tt_log2)), book: None }
    }

    /// Load an opening book (AF4B bytes). Returns the number of entries (0 on error).
    pub fn load_book(&mut self, bytes: &[u8]) -> usize {
        match Book::from_bytes(bytes) {
            Ok(b) => {
                let n = b.len();
                self.book = Some(Arc::new(b));
                n
            }
            Err(_) => 0,
        }
    }

    /// Per-column exact scores for the position after `moves` (zero-based digits), within a node
    /// budget. Returns 7 values: score, -1000 = full column, -2000 = budget exhausted (call
    /// again: the transposition table keeps the work done so far). Empty vec = invalid/terminal.
    pub fn analyze(&mut self, moves: &str, weak: bool, node_budget: f64) -> Vec<i32> {
        let Some(b) = board_from(moves) else { return vec![] };
        if b.is_terminal() {
            return vec![];
        }
        let mut out = vec![-1000; WIDTH];
        let mut budget = node_budget as u64;
        for (col, o) in out.iter_mut().enumerate() {
            if !b.can_play(col) {
                continue;
            }
            if b.is_winning_move(col) {
                *o = if weak { 1 } else { alphafour_core::solver::win_now_score(b.ply()) };
                continue;
            }
            let c = b.after(col);
            if c.is_full() {
                *o = 0;
                continue;
            }
            let mut s = Solver::new(self.tt.clone(), self.book.clone()).with_node_limit(budget.max(4096));
            let v = s.solve(&c, weak);
            if s.was_stopped() {
                *o = -2000;
            } else {
                *o = -v;
            }
            budget = budget.saturating_sub(s.nodes);
        }
        out
    }
}
