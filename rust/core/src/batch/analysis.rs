//! Search a fixed list of positions (evaluation, labelling, matches driven from Python).

use super::{dedup_requests, NN_OUT};
use crate::board::{Board, WIDTH};
use crate::cache::{NnCache, NnEval};
use crate::mcts::{Request, Search, SearchParams, SimResult};
use crate::rng::{mix_seed, Rng};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, Default)]
pub struct AnalysisResult {
    pub visits: [u32; WIDTH],
    /// Root W/D/L for the side to move.
    pub wdl: [f32; 3],
    /// Chosen column (-1 if the position is terminal).
    pub best: i8,
    /// Proven result for the side to move (+1/0/-1) or -2 if unproven.
    pub proven: i8,
    /// Raw network policy at the root (probabilities, this board's orientation).
    pub prior: [f32; WIDTH],
}

struct Slot {
    search: Search,
    rng: Rng,
    done: bool,
    req: Option<Request>,
    req_idx: Option<usize>,
    res: AnalysisResult,
}

pub struct AnalysisEngine {
    pub params: SearchParams,
    slots: Vec<Slot>,
    prev_keys: Vec<u64>,
    cache: NnCache,
    pool: rayon::ThreadPool,
    version: u32,
    seed: u64,
}

impl AnalysisEngine {
    pub fn new(params: SearchParams, n_threads: usize, cache_log2: u32, seed: u64) -> Self {
        AnalysisEngine {
            params,
            slots: Vec::new(),
            prev_keys: Vec::new(),
            cache: NnCache::new(cache_log2),
            pool: rayon::ThreadPoolBuilder::new().num_threads(n_threads.max(1)).build().expect("pool"),
            version: 0,
            seed,
        }
    }

    pub fn set_model_version(&mut self, v: u32) {
        if v != self.version {
            self.version = v;
            self.cache.bump_generation();
        }
    }

    /// Load positions to analyse with `visits` simulations each (no noise, temperature 0).
    pub fn load(&mut self, boards: &[Board], visits: u32) {
        self.slots.clear();
        self.prev_keys.clear();
        for (i, b) in boards.iter().enumerate() {
            let mut s = Search::new();
            s.reset_to(*b);
            s.begin(visits.max(1), false, false);
            let done = b.is_terminal();
            self.slots.push(Slot {
                search: s,
                rng: Rng::new(mix_seed(self.seed, i as u64)),
                done,
                req: None,
                req_idx: None,
                res: AnalysisResult { best: -1, proven: -2, ..Default::default() },
            });
        }
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn is_done(&self) -> bool {
        self.slots.iter().all(|s| s.done)
    }

    /// Same protocol as [`super::SelfPlayEngine::step`]; `out` must hold 2 × len() i64.
    pub fn step(&mut self, results: Option<&[f32]>, results_version: u32, out: &mut [i64]) -> usize {
        if let Some(res) = results {
            if results_version == self.version && self.cache.enabled() {
                for (i, &k) in self.prev_keys.iter().enumerate() {
                    if (i + 1) * NN_OUT <= res.len() {
                        self.cache.insert(k, &NnEval::from_row(&res[i * NN_OUT..(i + 1) * NN_OUT]));
                    }
                }
            }
        }
        let cache = &self.cache;
        let p = &self.params;
        self.pool.install(|| {
            self.slots.par_chunks_mut(8).for_each(|chunk| {
                for s in chunk {
                    s.advance(results, cache, p);
                }
            })
        });
        dedup_requests(self.slots.iter_mut().map(|s| (&s.req, &mut s.req_idx)), &mut self.prev_keys, out)
    }

    pub fn results(&self) -> Vec<AnalysisResult> {
        self.slots.iter().map(|s| s.res).collect()
    }
}

impl Slot {
    fn advance(&mut self, result: Option<&[f32]>, cache: &NnCache, p: &SearchParams) {
        if self.done {
            self.req = None;
            return;
        }
        if let Some(req) = self.req.take() {
            match (result, self.req_idx) {
                (Some(res), Some(i)) => {
                    let ev = NnEval::from_row(&res[i * NN_OUT..(i + 1) * NN_OUT]);
                    if self.search.tree.root().n == 0 && !self.search.root_expanded() {
                        let e = if req.mirrored { ev.mirrored() } else { ev };
                        self.res.prior = e.policy;
                    }
                    self.search.apply_eval(0, &ev, p, false);
                    self.search.clear_pendings();
                }
                _ => {
                    self.req = Some(req);
                    return;
                }
            }
        }
        let mut budget = p.max_resolved_per_step;
        loop {
            if self.search.done(p) {
                self.res.visits = self.search.root_child_visits();
                self.res.wdl = self.search.root_wdl_stm(p);
                self.res.best = self.search.choose_move(p, &mut self.rng, 0.0) as i8;
                self.res.proven = self.search.root_proven_stm(p).unwrap_or(-2);
                self.done = true;
                return;
            }
            match self.search.simulate(p, cache, false) {
                SimResult::Resolved => {
                    budget = budget.saturating_sub(1);
                    if budget == 0 {
                        return;
                    }
                }
                SimResult::NeedEval => {
                    self.req = Some(self.search.pendings()[0].req);
                    return;
                }
                SimResult::Collision => unreachable!(),
            }
        }
    }
}
