use super::node::*;
use super::params::SearchParams;
use super::tree::Tree;
use crate::board::{cols_of, Board, WIDTH};
use crate::cache::{NnCache, NnEval};
use crate::rng::Rng;
use rustc_hash::FxHashMap;

/// Anything that can answer cached network evaluations by canonical key.
pub trait EvalCache {
    fn lookup(&self, key: u64) -> Option<NnEval>;
}

impl EvalCache for NnCache {
    #[inline]
    fn lookup(&self, key: u64) -> Option<NnEval> {
        self.get(key)
    }
}

impl EvalCache for FxHashMap<u64, NnEval> {
    #[inline]
    fn lookup(&self, key: u64) -> Option<NnEval> {
        self.get(&key).copied()
    }
}

/// No cache.
pub struct NoCache;
impl EvalCache for NoCache {
    #[inline]
    fn lookup(&self, _key: u64) -> Option<NnEval> {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimResult {
    /// The simulation finished without the network (terminal, proven, cached or forced).
    Resolved,
    /// A leaf needs a network evaluation (see [`Search::pending`]).
    NeedEval,
    /// Selection ran into a leaf that is already waiting for the network (batched search).
    Collision,
}

/// A network request: the canonical orientation of a leaf position.
#[derive(Clone, Copy, Debug, Default)]
pub struct Request {
    pub key: u64,
    pub board: Board,
    pub mirrored: bool,
}

pub const MAX_PATH: usize = 43;

#[derive(Clone, Copy)]
pub struct PendingLeaf {
    path: [u32; MAX_PATH],
    len: u8,
    board: Board,
    cols: u8,
    pub req: Request,
}

enum Leaf {
    Resolved,
    NeedEval,
    Continue,
}

/// One MCTS search over a root position, usable by every engine.
#[derive(Clone)]
pub struct Search {
    pub tree: Tree,
    pub board: Board,
    pub target: u32,
    pub is_full: bool,
    noise_pending: bool,
    noised: bool,
    path: [u32; MAX_PATH],
    path_len: usize,
    pendings: Vec<PendingLeaf>,
}

impl Default for Search {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn exact_wdl_stm(bound: u8) -> [f32; 3] {
    // bound is from the mover-into view; return the view of the side to move at the node
    match bound {
        WIN => [0.0, 0.0, 1.0],
        LOSS => [1.0, 0.0, 0.0],
        _ => [0.0, 1.0, 0.0],
    }
}

impl Search {
    pub fn new() -> Self {
        Search {
            tree: Tree::new(),
            board: Board::new(),
            target: 0,
            is_full: false,
            noise_pending: false,
            noised: false,
            path: [0; MAX_PATH],
            path_len: 0,
            pendings: Vec::new(),
        }
    }

    /// Start a fresh tree at `board`.
    pub fn reset_to(&mut self, board: Board) {
        self.tree.reset();
        self.board = board;
        self.pendings.clear();
        self.noise_pending = false;
        self.noised = false;
    }

    /// Begin a search on the current root (keeps a reused tree).
    pub fn begin(&mut self, target: u32, is_full: bool, noise: bool) {
        self.target = target;
        self.is_full = is_full;
        self.noise_pending = noise;
        self.noised = false;
        self.pendings.clear();
    }

    #[inline]
    pub fn root_expanded(&self) -> bool {
        self.tree.root().is_expanded()
    }

    pub fn done(&self, p: &SearchParams) -> bool {
        let r = self.tree.root();
        if !r.is_expanded() {
            return false;
        }
        if r.n_children <= 1 {
            return true;
        }
        if p.solver_bounds && r.bound != UNKNOWN {
            return true;
        }
        r.n >= self.target
    }

    /// Root has a single legal / non-losing move (no search needed).
    pub fn root_forced(&self) -> bool {
        let r = self.tree.root();
        r.is_expanded() && r.n_children == 1
    }

    pub fn maybe_apply_noise(&mut self, p: &SearchParams, rng: &mut Rng) {
        if !self.noise_pending || !self.root_expanded() {
            return;
        }
        self.noise_pending = false;
        let r = *self.tree.root();
        let k = r.n_children as usize;
        if k < 2 || p.dirichlet_eps <= 0.0 {
            return;
        }
        let mut eta = [0f32; WIDTH];
        rng.dirichlet(p.dirichlet_alpha as f64, &mut eta[..k]);
        for (j, e) in eta.iter().enumerate().take(k) {
            let c = &mut self.tree.nodes[r.first_child as usize + j];
            c.prior = (1.0 - p.dirichlet_eps) * c.prior + p.dirichlet_eps * e;
        }
        self.noised = true;
    }

    pub fn pendings(&self) -> &[PendingLeaf] {
        &self.pendings
    }

    pub fn has_pending(&self) -> bool {
        !self.pendings.is_empty()
    }

    /// Run one simulation. With `batched`, leaves waiting for the network receive virtual losses
    /// so several can be gathered; otherwise at most one may be pending.
    pub fn simulate<C: EvalCache + ?Sized>(&mut self, p: &SearchParams, cache: &C, batched: bool) -> SimResult {
        debug_assert!(batched || self.pendings.is_empty());
        self.path[0] = 0;
        self.path_len = 1;
        let mut idx = 0u32;
        let mut b = self.board;
        loop {
            let node = self.tree.nodes[idx as usize];
            if idx != 0 && (node.is_exact() || (p.solver_bounds && node.bound != UNKNOWN)) {
                let ml = if node.flags & TERMINAL != 0 {
                    0.0
                } else if node.is_exact() {
                    if node.bound == LOSS { 1.0 } else { 2.0 }
                } else {
                    node.mean_moves_left()
                };
                let path_len = self.path_len;
                self.tree.backup(&self.path[..path_len], exact_wdl_stm(node.bound), ml, false);
                return SimResult::Resolved;
            }
            if node.flags & PENDING != 0 {
                return SimResult::Collision;
            }
            if !node.is_expanded() {
                match self.handle_leaf(idx, b, p, cache, batched) {
                    Leaf::Resolved => return SimResult::Resolved,
                    Leaf::NeedEval => return SimResult::NeedEval,
                    Leaf::Continue => {}
                }
            }
            let fpu = if idx == 0 && self.noised { p.fpu_root_noised } else { p.fpu_reduction };
            let ch = self.tree.select_child(idx, p, fpu);
            b.play_col(self.tree.nodes[ch as usize].mv as usize);
            if self.path_len >= MAX_PATH {
                // cannot happen in a legal game (≤ 42 plies), keep the guard anyway
                return SimResult::Resolved;
            }
            self.path[self.path_len] = ch;
            self.path_len += 1;
            idx = ch;
        }
    }

    fn handle_leaf<C: EvalCache + ?Sized>(
        &mut self,
        idx: u32,
        b: Board,
        p: &SearchParams,
        cache: &C,
        batched: bool,
    ) -> Leaf {
        let is_root = idx == 0;
        let path_len = self.path_len;
        let cols: u8;
        if p.tactics {
            let mut all_lose = false;
            if b.can_win_next() {
                if !is_root {
                    let n = &mut self.tree.nodes[idx as usize];
                    n.bound = LOSS;
                    n.flags |= EXACT;
                    self.tree.backup(&self.path[..path_len], [1.0, 0.0, 0.0], 1.0, false);
                    if p.solver_bounds {
                        self.tree.propagate_bounds(&self.path[..path_len]);
                    }
                    return Leaf::Resolved;
                }
                cols = cols_of(b.winning_cells() & b.possible());
            } else {
                let nl = b.non_losing_moves();
                if nl == 0 {
                    if !is_root {
                        let n = &mut self.tree.nodes[idx as usize];
                        n.bound = WIN;
                        n.flags |= EXACT;
                        self.tree.backup(&self.path[..path_len], [0.0, 0.0, 1.0], 2.0, false);
                        if p.solver_bounds {
                            self.tree.propagate_bounds(&self.path[..path_len]);
                        }
                        return Leaf::Resolved;
                    }
                    cols = b.legal_cols();
                    all_lose = true;
                } else {
                    cols = cols_of(nl);
                }
            }
            if cols.count_ones() == 1 || all_lose {
                self.tree.expand(idx, &b, cols, &[1.0; WIDTH], 1.0);
                if all_lose {
                    let n = self.tree.nodes[idx as usize];
                    for k in 0..n.n_children as usize {
                        let c = &mut self.tree.nodes[n.first_child as usize + k];
                        if c.bound == UNKNOWN {
                            c.bound = LOSS;
                            c.flags |= EXACT;
                        }
                    }
                }
                if p.solver_bounds {
                    self.tree.propagate_bounds(&self.path[..path_len]);
                }
                return if is_root { Leaf::Resolved } else { Leaf::Continue };
            }
        } else {
            cols = b.legal_cols();
            if is_root && cols.count_ones() == 1 {
                self.tree.expand(idx, &b, cols, &[1.0; WIDTH], 1.0);
                return Leaf::Resolved;
            }
        }
        let (cb, mirrored) = b.canonical();
        let key = cb.key();
        if let Some(ev) = cache.lookup(key) {
            let ev = if mirrored { ev.mirrored() } else { ev };
            let path = self.path;
            self.expand_and_backup(&path[..path_len], b, cols, &ev, p, false);
            return Leaf::Resolved;
        }
        if batched {
            self.tree.add_vloss(&self.path[..path_len]);
            self.tree.nodes[idx as usize].flags |= PENDING;
        }
        let mut pl = PendingLeaf {
            path: [0; MAX_PATH],
            len: path_len as u8,
            board: b,
            cols,
            req: Request { key, board: cb, mirrored },
        };
        pl.path[..path_len].copy_from_slice(&self.path[..path_len]);
        self.pendings.push(pl);
        Leaf::NeedEval
    }

    fn expand_and_backup(&mut self, path: &[u32], b: Board, cols: u8, ev: &NnEval, p: &SearchParams, vl: bool) {
        let idx = *path.last().unwrap();
        self.tree.expand(idx, &b, cols, &ev.policy, p.policy_temp);
        self.tree.backup(path, ev.wdl, ev.moves_left, vl);
        if p.solver_bounds {
            self.tree.propagate_bounds(path);
        }
    }

    /// Apply the evaluation of pending leaf `i` (`ev` in the canonical orientation of its
    /// request). Pending leaves must be resolved with `finish_pendings` afterwards.
    pub fn apply_eval(&mut self, i: usize, ev_canonical: &NnEval, p: &SearchParams, batched: bool) {
        let pl = self.pendings[i];
        let ev = if pl.req.mirrored { ev_canonical.mirrored() } else { *ev_canonical };
        let idx = pl.path[pl.len as usize - 1];
        self.tree.nodes[idx as usize].flags &= !PENDING;
        self.expand_and_backup(&pl.path[..pl.len as usize], pl.board, pl.cols, &ev, p, batched);
    }

    pub fn clear_pendings(&mut self) {
        self.pendings.clear();
    }

    // ---------------------------------------------------------------- results

    pub fn root_child_visits(&self) -> [u32; WIDTH] {
        let mut v = [0u32; WIDTH];
        for c in self.tree.children(0) {
            v[c.mv as usize] = c.n;
        }
        v
    }

    /// Policy training target (visit counts), restricted by proven bounds when enabled.
    pub fn policy_target(&self, p: &SearchParams) -> [u16; WIDTH] {
        let root = self.tree.root();
        let ch = self.tree.children(0);
        let keep = |c: &Node| -> bool {
            if !p.solver_bounds {
                return true;
            }
            match root.bound {
                LOSS => c.bound == WIN,  // side to move wins: only winning moves
                DRAW => c.bound == DRAW, // proven draw: only drawing moves
                WIN => true,             // every move loses
                _ => c.bound != LOSS,
            }
        };
        let mut t = [0u16; WIDTH];
        for c in ch {
            if keep(c) {
                t[c.mv as usize] = c.n.min(65535) as u16;
            }
        }
        if t.iter().all(|&v| v == 0) {
            for c in ch {
                if keep(c) {
                    t[c.mv as usize] = 1;
                }
            }
        }
        if t.iter().all(|&v| v == 0) {
            for c in ch {
                t[c.mv as usize] = 1;
            }
        }
        t
    }

    /// Root W/D/L from the side to move's view (exact if proven).
    pub fn root_wdl_stm(&self, p: &SearchParams) -> [f32; 3] {
        let r = self.tree.root();
        if p.solver_bounds && r.bound != UNKNOWN {
            return exact_wdl_stm(r.bound);
        }
        if r.n == 0 {
            return [1.0 / 3.0; 3];
        }
        let n = r.n as f32;
        let w = (r.w / n).clamp(0.0, 1.0);
        let d = (r.d / n).clamp(0.0, 1.0);
        let l = (1.0 - w - d).max(0.0);
        [l, d, w]
    }

    /// Proven result for the side to move: +1 win, 0 draw, -1 loss.
    pub fn root_proven_stm(&self, p: &SearchParams) -> Option<i8> {
        if !p.solver_bounds {
            return None;
        }
        match self.tree.root().bound {
            LOSS => Some(1),
            WIN => Some(-1),
            DRAW => Some(0),
            _ => None,
        }
    }

    /// Mean plies-to-end at the root.
    pub fn root_moves_left(&self) -> f32 {
        self.tree.root().mean_moves_left()
    }

    /// Choose the move to play.
    pub fn choose_move(&self, p: &SearchParams, rng: &mut Rng, temperature: f32) -> usize {
        let ch = self.tree.children(0);
        debug_assert!(!ch.is_empty());
        if ch.len() == 1 {
            return ch[0].mv as usize;
        }
        if p.solver_bounds {
            let mut best_win: Option<&Node> = None;
            for c in ch.iter().filter(|c| c.bound == WIN) {
                if c.flags & TERMINAL != 0 {
                    return c.mv as usize;
                }
                best_win = match best_win {
                    None => Some(c),
                    Some(b) if c.mean_moves_left() < b.mean_moves_left() => Some(c),
                    s => s,
                };
            }
            if let Some(c) = best_win {
                return c.mv as usize;
            }
        }
        let cand = |c: &&Node| !(p.solver_bounds && c.bound == LOSS);
        if !ch.iter().any(|c| cand(&c)) {
            // every move loses: delay the loss
            let mut b = &ch[0];
            for c in ch {
                if c.mean_moves_left() > b.mean_moves_left() {
                    b = c;
                }
            }
            return b.mv as usize;
        }
        if temperature > 0.0 {
            let mut w = [0f32; WIDTH];
            let mut cols = [0usize; WIDTH];
            let mut k = 0;
            for c in ch.iter().filter(cand) {
                w[k] = (c.n as f32).powf(1.0 / temperature);
                cols[k] = c.mv as usize;
                k += 1;
            }
            if let Some(i) = rng.weighted(&w[..k]) {
                return cols[i];
            }
        }
        let mut best: Option<&Node> = None;
        for c in ch.iter().filter(cand) {
            best = match best {
                None => Some(c),
                Some(b) => {
                    let better = c.n > b.n || (c.n == b.n && (c.q(), c.prior) > (b.q(), b.prior));
                    if better {
                        Some(c)
                    } else {
                        Some(b)
                    }
                }
            };
        }
        best.unwrap().mv as usize
    }

    /// Play `col` at the root, keeping the subtree if `reuse`.
    pub fn advance(&mut self, col: usize, reuse: bool) {
        let child = self.tree.child_for_col(0, col);
        self.board.play_col(col);
        self.pendings.clear();
        self.noise_pending = false;
        self.noised = false;
        match (reuse, child) {
            (true, Some(c)) => self.tree.reroot(c),
            _ => self.tree.reset(),
        }
    }
}
