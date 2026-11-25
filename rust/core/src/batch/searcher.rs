//! Single-game interactive search with virtual losses (play CLI, web worker via WASM).

use super::NN_OUT;
use crate::board::{Board, WIDTH};
use crate::cache::NnEval;
use crate::mcts::{SearchParams, SimResult, Search};
use crate::rng::Rng;
use rustc_hash::FxHashMap;

pub struct Searcher {
    pub params: SearchParams,
    search: Search,
    cache: FxHashMap<u64, NnEval>,
    rng: Rng,
    pub sims: u64,
    root_prior: Option<[f32; WIDTH]>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SearchInfo {
    pub visits: [u32; WIDTH],
    /// Mean value of each root child for the side to move, in [-1, 1] (NaN if unvisited).
    pub q: [f32; WIDTH],
    pub prior: [f32; WIDTH],
    pub wdl: [f32; 3],
    pub proven: i8,
    pub root_n: u32,
    pub moves_left: f32,
}

impl Searcher {
    pub fn new(params: SearchParams, seed: u64) -> Self {
        Searcher { params, search: Search::new(), cache: FxHashMap::default(), rng: Rng::new(seed), sims: 0, root_prior: None }
    }

    pub fn board(&self) -> Board {
        self.search.board
    }

    pub fn set_board(&mut self, b: Board) {
        self.search.reset_to(b);
        self.root_prior = None;
    }

    /// Play a move at the root (keeps the subtree when tree reuse is on).
    pub fn play(&mut self, col: usize) {
        self.search.advance(col, self.params.tree_reuse);
        self.root_prior = None;
    }

    /// Start (or extend) a search: stop once the root has `visits` visits.
    pub fn begin(&mut self, visits: u32) {
        self.search.begin(visits.max(1), false, false);
    }

    pub fn done(&self) -> bool {
        self.search.done(&self.params)
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    /// Collect up to `max_leaves` positions needing evaluation; writes canonical (pos, mask)
    /// pairs into `out` and returns how many.
    pub fn gather(&mut self, max_leaves: usize, out: &mut [i64]) -> usize {
        let mut guard = 0;
        while self.search.pendings().len() < max_leaves && !self.search.done(&self.params) {
            match self.search.simulate(&self.params, &self.cache, true) {
                SimResult::Resolved => {
                    self.sims += 1;
                    guard += 1;
                    if guard > 4 * max_leaves + 64 {
                        break;
                    }
                }
                SimResult::NeedEval => self.sims += 1,
                SimResult::Collision => break,
            }
        }
        let n = self.search.pendings().len();
        for (i, pl) in self.search.pendings().iter().enumerate() {
            out[2 * i] = pl.req.board.pos as i64;
            out[2 * i + 1] = pl.req.board.mask as i64;
        }
        n
    }

    /// Canonical boards of the pending leaves (for callers that build planes themselves).
    pub fn pending_boards(&self) -> Vec<Board> {
        self.search.pendings().iter().map(|p| p.req.board).collect()
    }

    /// Apply network outputs (one row per pending leaf, in gather order).
    pub fn apply(&mut self, results: &[f32]) {
        let n = self.search.pendings().len();
        for i in 0..n {
            let ev = NnEval::from_row(&results[i * NN_OUT..(i + 1) * NN_OUT]);
            let req = self.search.pendings()[i].req;
            self.cache.insert(req.key, ev);
            if self.root_prior.is_none() && !self.search.root_expanded() && i == 0 {
                let e = if req.mirrored { ev.mirrored() } else { ev };
                self.root_prior = Some(e.policy);
            }
            self.search.apply_eval(i, &ev, &self.params, true);
        }
        self.search.clear_pendings();
    }

    pub fn info(&self) -> SearchInfo {
        let mut inf = SearchInfo { q: [f32::NAN; WIDTH], ..Default::default() };
        for c in self.search.tree.children(0) {
            let col = c.mv as usize;
            inf.visits[col] = c.n;
            inf.prior[col] = c.prior;
            if c.n > 0 {
                inf.q[col] = c.q();
            }
            if self.params.solver_bounds && c.bound != crate::mcts::UNKNOWN {
                inf.q[col] = c.bound_value();
            }
        }
        if let Some(p) = self.root_prior {
            inf.prior = p;
        }
        inf.wdl = self.search.root_wdl_stm(&self.params);
        inf.proven = self.search.root_proven_stm(&self.params).unwrap_or(-2);
        inf.root_n = self.search.tree.root().n;
        inf.moves_left = self.search.root_moves_left();
        inf
    }

    pub fn best_move(&mut self, temperature: f32) -> usize {
        self.search.choose_move(&self.params, &mut self.rng, temperature)
    }
}
