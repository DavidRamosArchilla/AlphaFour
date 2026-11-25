//! Batched self-play: thousands of concurrent games, one network request per game per step.

use super::{dedup_requests, NN_OUT};
use crate::board::{Board, WIDTH};
use crate::cache::{NnCache, NnEval};
use crate::mcts::{Request, Search, SearchParams, SimResult};
use crate::records::{flags, GameRecord, Sample};
use crate::rng::{mix_seed, Rng};
use rayon::prelude::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Prefix,
    Search,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct SlotStats {
    pub sims: u64,
    pub nn_requests: u64,
    pub cache_hits: u64,
    pub moves: u64,
    pub games: u64,
    pub samples: u64,
    pub first_wins: u64,
    pub second_wins: u64,
    pub draws: u64,
    pub adjudicated: u64,
    pub plies: u64,
}

impl SlotStats {
    fn add(&mut self, o: &SlotStats) {
        self.sims += o.sims;
        self.nn_requests += o.nn_requests;
        self.cache_hits += o.cache_hits;
        self.moves += o.moves;
        self.games += o.games;
        self.samples += o.samples;
        self.first_wins += o.first_wins;
        self.second_wins += o.second_wins;
        self.draws += o.draws;
        self.adjudicated += o.adjudicated;
        self.plies += o.plies;
    }
}

struct GameSlot {
    search: Search,
    rng: Rng,
    phase: Phase,
    prefix_left: u32,
    prefix_plies: u32,
    moves: [u8; 42],
    n_moves: usize,
    samples: Vec<Sample>,
    /// Request emitted in the last step: (key, canonical board, mirrored).
    req: Option<Request>,
    /// Row of the result buffer answering our previous request.
    req_idx: Option<usize>,
    out_samples: Vec<Sample>,
    out_games: Vec<GameRecord>,
    slot_id: u64,
    n_slots: u64,
    games_started: u64,
    game_seq: u64,
    version_start: u32,
    stats: SlotStats,
}

impl GameSlot {
    fn new(slot_id: u64, n_slots: u64, seed: u64) -> Self {
        GameSlot {
            search: Search::new(),
            rng: Rng::new(mix_seed(seed, slot_id)),
            phase: Phase::Search,
            prefix_left: 0,
            prefix_plies: 0,
            moves: [0; 42],
            n_moves: 0,
            samples: Vec::with_capacity(48),
            req: None,
            req_idx: None,
            out_samples: Vec::new(),
            out_games: Vec::new(),
            slot_id,
            n_slots,
            games_started: 0,
            game_seq: 0,
            version_start: 0,
            stats: SlotStats::default(),
        }
    }

    fn start_game(&mut self, p: &SearchParams, version: u32) {
        self.game_seq = self.slot_id + self.games_started * self.n_slots;
        self.games_started += 1;
        self.version_start = version;
        self.n_moves = 0;
        self.samples.clear();
        self.search.reset_to(Board::new());
        self.prefix_plies = 0;
        if p.prefix_prob > 0.0 && p.prefix_max > 0 && self.rng.next_f32() < p.prefix_prob {
            self.prefix_left = 1 + self.rng.below(p.prefix_max);
            self.phase = Phase::Prefix;
        } else {
            self.prefix_left = 0;
            self.phase = Phase::Search;
            self.new_search(p);
        }
    }

    fn new_search(&mut self, p: &SearchParams) {
        let full = self.rng.next_f32() < p.p_full;
        let target = if full { p.full_visits } else { p.fast_visits };
        self.search.begin(target.max(1), full, full && p.dirichlet_eps > 0.0);
    }

    /// Play one random-prefix move from the raw policy (`ev` in the board's orientation).
    fn prefix_step(&mut self, ev: &NnEval, p: &SearchParams, version: u32) {
        let b = self.search.board;
        let legal = b.legal_cols();
        let mut w = [0f32; WIDTH];
        for (c, wc) in w.iter_mut().enumerate() {
            if legal & (1 << c) != 0 {
                *wc = ev.policy[c].max(1e-6).powf(1.0 / p.prefix_temp.max(1e-3));
            }
        }
        let col = self.rng.weighted(&w).unwrap_or_else(|| (0..WIDTH).find(|&c| legal & (1 << c) != 0).unwrap());
        let mut nb = b;
        nb.play_col(col);
        self.moves[self.n_moves] = col as u8;
        self.n_moves += 1;
        self.prefix_plies += 1;
        self.prefix_left -= 1;
        if nb.is_terminal() {
            // a prefix that ends the game is discarded
            self.start_game(p, version);
            return;
        }
        self.search.reset_to(nb);
        if self.prefix_left == 0 {
            self.phase = Phase::Search;
            self.new_search(p);
        }
    }

    fn finish_move(&mut self, p: &SearchParams, version: u32) {
        let s = &self.search;
        let ply = s.board.ply();
        let searched = self.n_moves as u32 - self.prefix_plies;
        let temp = if searched < p.temp_plies { p.temperature } else { p.final_temperature };
        let col = s.choose_move(p, &mut self.rng, temp);
        let forced = s.root_forced();
        let counts = s.root_child_visits();
        // opponent-policy target of the previous recorded sample
        if let Some(last) = self.samples.last_mut() {
            if last.ply as usize + 1 == ply && !forced {
                for c in 0..WIDTH {
                    last.opp_visits[c] = counts[c].min(65535) as u16;
                }
                last.flags |= flags::HAS_OPP;
            }
        }
        let proven = s.root_proven_stm(p);
        if (s.is_full || p.record_fast) && (!forced || p.record_forced) {
            let wdl = s.root_wdl_stm(p);
            let mut f = 0u8;
            if s.is_full {
                f |= flags::FULL;
            }
            if proven.is_some() {
                f |= flags::PROVEN;
            }
            if forced {
                f |= flags::FORCED;
            }
            let q = |x: f32| (x.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
            self.samples.push(Sample {
                pos: s.board.pos,
                mask: s.board.mask,
                visits: s.policy_target(p),
                opp_visits: [0; 7],
                search_wdl: [q(wdl[0]), q(wdl[1]), q(wdl[2])],
                outcome: 0,
                moves_left: 0,
                ply: ply as u8,
                flags: f,
                _pad: [0; 2],
                model_version: version,
                game_seq: self.game_seq as u32,
            });
            self.stats.samples += 1;
        }
        self.stats.moves += 1;
        if p.adjudicate && p.solver_bounds {
            if let Some(r) = proven {
                // r is from the side to move's view
                let first = if s.board.side_to_move_is_first() { r } else { -r };
                let est = s.root_moves_left().max(1.0);
                self.finish_game(first, true, est, version, p);
                return;
            }
        }
        self.moves[self.n_moves] = col as u8;
        self.n_moves += 1;
        self.search.advance(col, p.tree_reuse);
        let b = self.search.board;
        if b.last_mover_won() {
            // the player who just moved won; it is the first player iff the new side to move is not
            let first = if b.side_to_move_is_first() { -1 } else { 1 };
            self.finish_game(first, false, 0.0, version, p);
        } else if b.is_full() {
            self.finish_game(0, false, 0.0, version, p);
        } else {
            self.new_search(p);
        }
    }

    fn finish_game(&mut self, result_first: i8, adjudicated: bool, extra_plies: f32, version: u32, p: &SearchParams) {
        let end_ply = self.search.board.ply() as f32 + if adjudicated { extra_plies } else { 0.0 };
        for s in self.samples.iter_mut() {
            let stm_first = s.ply % 2 == 0;
            s.outcome = if stm_first { result_first } else { -result_first };
            s.moves_left = (end_ply - s.ply as f32).round().clamp(0.0, 42.0) as u8;
            if adjudicated {
                s.flags |= flags::ADJUDICATED;
            }
        }
        self.out_samples.extend_from_slice(&self.samples);
        self.samples.clear();
        let mut g = GameRecord {
            game_seq: self.game_seq,
            version_start: self.version_start,
            version_end: version,
            n_plies: self.n_moves as u8,
            prefix_plies: self.prefix_plies as u8,
            result: result_first,
            flags: adjudicated as u8,
            ..Default::default()
        };
        g.moves[..self.n_moves].copy_from_slice(&self.moves[..self.n_moves]);
        self.out_games.push(g);
        self.stats.games += 1;
        self.stats.plies += self.n_moves as u64;
        match result_first {
            1 => self.stats.first_wins += 1,
            -1 => self.stats.second_wins += 1,
            _ => self.stats.draws += 1,
        }
        if adjudicated {
            self.stats.adjudicated += 1;
        }
        self.start_game(p, version);
    }

    /// Consume our previous result (if any) and run until the next network request.
    fn advance(&mut self, result: Option<&[f32]>, cache: &NnCache, p: &SearchParams, version: u32) {
        if let Some(req) = self.req.take() {
            match (result, self.req_idx) {
                (Some(res), Some(i)) => {
                    let ev = NnEval::from_row(&res[i * NN_OUT..(i + 1) * NN_OUT]);
                    match self.phase {
                        Phase::Prefix => {
                            let ev = if req.mirrored { ev.mirrored() } else { ev };
                            self.prefix_step(&ev, p, version);
                        }
                        Phase::Search => {
                            self.search.apply_eval(0, &ev, p, false);
                            self.search.clear_pendings();
                        }
                    }
                }
                _ => {
                    // no answer delivered: ask again
                    self.req = Some(req);
                    return;
                }
            }
        }
        let mut budget = p.max_resolved_per_step;
        loop {
            match self.phase {
                Phase::Prefix => {
                    let (cb, mirrored) = self.search.board.canonical();
                    let key = cb.key();
                    if let Some(ev) = cache.get(key) {
                        self.stats.cache_hits += 1;
                        let ev = if mirrored { ev.mirrored() } else { ev };
                        self.prefix_step(&ev, p, version);
                        continue;
                    }
                    self.req = Some(Request { key, board: cb, mirrored });
                    self.stats.nn_requests += 1;
                    return;
                }
                Phase::Search => {
                    self.search.maybe_apply_noise(p, &mut self.rng);
                    if self.search.done(p) {
                        self.finish_move(p, version);
                        continue;
                    }
                    debug_assert!(!self.search.has_pending());
                    match self.search.simulate(p, cache, false) {
                        SimResult::Resolved => {
                            self.stats.sims += 1;
                            budget = budget.saturating_sub(1);
                            if budget == 0 {
                                return;
                            }
                        }
                        SimResult::NeedEval => {
                            self.stats.sims += 1;
                            self.stats.nn_requests += 1;
                            self.req = Some(self.search.pendings()[0].req);
                            return;
                        }
                        SimResult::Collision => unreachable!("collision without batching"),
                    }
                }
            }
        }
    }
}

/// Batched self-play engine. Games are split into groups; each `step(group, ...)` advances one
/// group so that CPU work on one group overlaps GPU work on the other.
pub struct SelfPlayEngine {
    pub params: SearchParams,
    groups: Vec<Vec<GameSlot>>,
    prev_keys: Vec<Vec<u64>>,
    cache: NnCache,
    pool: rayon::ThreadPool,
    version: u32,
    started: bool,
}

impl SelfPlayEngine {
    pub fn new(
        params: SearchParams,
        games_per_group: usize,
        n_groups: usize,
        n_threads: usize,
        cache_log2: u32,
        seed: u64,
    ) -> Self {
        let n_slots = (games_per_group * n_groups) as u64;
        let groups = (0..n_groups)
            .map(|g| {
                (0..games_per_group)
                    .map(|i| GameSlot::new((g * games_per_group + i) as u64, n_slots, seed))
                    .collect()
            })
            .collect();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(n_threads.max(1)).build().expect("thread pool");
        SelfPlayEngine {
            params,
            groups,
            prev_keys: vec![Vec::new(); n_groups],
            cache: NnCache::new(cache_log2),
            pool,
            version: 0,
            started: false,
        }
    }

    pub fn games_per_group(&self) -> usize {
        self.groups.first().map_or(0, |g| g.len())
    }

    pub fn n_groups(&self) -> usize {
        self.groups.len()
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    /// Model weights changed: tag new samples and invalidate the cache.
    pub fn set_model_version(&mut self, v: u32) {
        if v != self.version {
            self.version = v;
            self.cache.bump_generation();
        }
    }

    pub fn set_params(&mut self, p: SearchParams) {
        self.params = p;
    }

    /// Advance one group.
    ///
    /// * `results`: network outputs (`NN_OUT` floats per row) for the unique requests this group
    ///   emitted in its previous step, or None on the first call.
    /// * `results_version`: model version that produced `results` (used for cache inserts).
    /// * `out`: buffer of at least `2 * games_per_group` i64 receiving (pos, mask) pairs of the
    ///   canonical positions to evaluate next. Returns the number of rows written.
    pub fn step(&mut self, group: usize, results: Option<&[f32]>, results_version: u32, out: &mut [i64]) -> usize {
        if !self.started {
            self.started = true;
            let p = self.params.clone();
            let v = self.version;
            for g in self.groups.iter_mut() {
                for s in g.iter_mut() {
                    s.start_game(&p, v);
                }
            }
        }
        // 1. cache inserts (sequential, deterministic order)
        if let Some(res) = results {
            if results_version == self.version && self.cache.enabled() {
                let keys = &self.prev_keys[group];
                for (i, &k) in keys.iter().enumerate() {
                    if (i + 1) * NN_OUT <= res.len() {
                        self.cache.insert(k, &NnEval::from_row(&res[i * NN_OUT..(i + 1) * NN_OUT]));
                    }
                }
            }
        }
        // 2. parallel advance
        let cache = &self.cache;
        let p = &self.params;
        let version = self.version;
        let slots = &mut self.groups[group];
        self.pool.install(|| {
            slots.par_chunks_mut(8).for_each(|chunk| {
                for s in chunk {
                    s.advance(results, cache, p, version);
                }
            })
        });
        // 3. dedup requests into `out`
        dedup_requests(
            slots.iter_mut().map(|s| (&s.req, &mut s.req_idx)),
            &mut self.prev_keys[group],
            out,
        )
    }

    /// Collect finished samples and games.
    pub fn drain(&mut self) -> (Vec<Sample>, Vec<GameRecord>) {
        let mut s = Vec::new();
        let mut g = Vec::new();
        for grp in self.groups.iter_mut() {
            for slot in grp.iter_mut() {
                s.append(&mut slot.out_samples);
                g.append(&mut slot.out_games);
            }
        }
        (s, g)
    }

    pub fn stats(&mut self, reset: bool) -> SlotStats {
        let mut t = SlotStats::default();
        for grp in self.groups.iter_mut() {
            for slot in grp.iter_mut() {
                t.add(&slot.stats);
                if reset {
                    slot.stats = SlotStats::default();
                }
            }
        }
        t
    }

    pub fn cache_stats(&self) -> (u64, u64) {
        (self.cache.hits, self.cache.inserts)
    }
}
