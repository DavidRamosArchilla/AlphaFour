use super::node::*;
use super::params::SearchParams;
use crate::board::{Board, SIZE, WIDTH};

/// Arena-allocated search tree. Node 0 is the root.
#[derive(Clone)]
pub struct Tree {
    pub nodes: Vec<Node>,
    spare: Vec<Node>,
    stack: Vec<(u32, u32)>,
}

impl Default for Tree {
    fn default() -> Self {
        Self::new()
    }
}

impl Tree {
    pub fn new() -> Self {
        let mut t = Tree { nodes: Vec::with_capacity(1024), spare: Vec::new(), stack: Vec::new() };
        t.reset();
        t
    }

    pub fn reset(&mut self) {
        self.nodes.clear();
        self.nodes.push(Node::new(u8::MAX, 1.0));
    }

    #[inline]
    pub fn root(&self) -> &Node {
        &self.nodes[0]
    }

    #[inline]
    pub fn children(&self, idx: u32) -> &[Node] {
        let n = &self.nodes[idx as usize];
        if n.first_child == NONE {
            &[]
        } else {
            &self.nodes[n.first_child as usize..n.first_child as usize + n.n_children as usize]
        }
    }

    /// Index of the child of `idx` playing column `col`.
    pub fn child_for_col(&self, idx: u32, col: usize) -> Option<u32> {
        let n = &self.nodes[idx as usize];
        if n.first_child == NONE {
            return None;
        }
        (0..n.n_children as u32).map(|k| n.first_child + k).find(|&c| self.nodes[c as usize].mv as usize == col)
    }

    /// Create the children of `idx` for the columns in `cols` (bitmask). `policy` holds raw
    /// probabilities over the 7 columns in this board's orientation; they are restricted to
    /// `cols`, sharpened/flattened by `temp` and renormalised. Children that end the game get
    /// TERMINAL|EXACT flags and their bound.
    pub fn expand(&mut self, idx: u32, board: &Board, cols: u8, policy: &[f32; WIDTH], temp: f32) {
        debug_assert!(!self.nodes[idx as usize].is_expanded());
        let mut pri = [0f32; WIDTH];
        let mut s = 0.0;
        for c in 0..WIDTH {
            if cols & (1 << c) != 0 {
                let p = policy[c].max(0.0);
                let p = if temp == 1.0 { p } else { p.powf(1.0 / temp.max(1e-3)) };
                pri[c] = p;
                s += p;
            }
        }
        let k = cols.count_ones() as f32;
        let first = self.nodes.len() as u32;
        let full_after = board.ply() + 1 == SIZE;
        for (c, &p) in pri.iter().enumerate() {
            if cols & (1 << c) == 0 {
                continue;
            }
            let prior = if s > 1e-12 && s.is_finite() { p / s } else { 1.0 / k };
            let mut ch = Node::new(c as u8, prior);
            if board.is_winning_move(c) {
                ch.bound = WIN;
                ch.flags |= TERMINAL | EXACT;
            } else if full_after {
                ch.bound = DRAW;
                ch.flags |= TERMINAL | EXACT;
            }
            self.nodes.push(ch);
        }
        let n = &mut self.nodes[idx as usize];
        n.first_child = first;
        n.n_children = cols.count_ones() as u8;
    }

    /// PUCT selection among the children of `idx`.
    pub fn select_child(&self, idx: u32, p: &SearchParams, fpu_reduction: f32) -> u32 {
        let node = &self.nodes[idx as usize];
        let first = node.first_child as usize;
        let nc = node.n_children as usize;
        let parent_n = (node.n + node.vloss as u32) as f32;
        let c = p.c_init + ((parent_n + p.c_base + 1.0) / p.c_base).ln();
        let sqrt_n = parent_n.max(1.0).sqrt();
        // Parent value from the side to move's view (= children's view).
        let parent_q = if node.n + node.vloss as u32 > 0 { -node.q() } else { 0.0 };
        let mut visited_p = 0.0f32;
        for ch in &self.nodes[first..first + nc] {
            if ch.n + ch.vloss as u32 > 0 {
                visited_p += ch.prior;
            }
        }
        let fpu = parent_q - fpu_reduction * visited_p.sqrt();
        let mut best = NONE;
        let mut best_score = f32::NEG_INFINITY;
        for i in first..first + nc {
            let ch = &self.nodes[i];
            let n_eff = ch.n + ch.vloss as u32;
            let q = if p.solver_bounds && ch.bound != UNKNOWN {
                match ch.bound {
                    WIN => return i as u32,
                    LOSS => continue,
                    _ => 0.0,
                }
            } else if n_eff == 0 {
                fpu
            } else {
                ch.q()
            };
            let u = c * ch.prior * sqrt_n / (1.0 + n_eff as f32);
            let s = q + u;
            if s > best_score {
                best_score = s;
                best = i as u32;
            }
        }
        if best == NONE {
            // Every child is a proven loss (node should already be proven): delay the loss.
            let mut bi = first;
            for i in first..first + nc {
                if self.nodes[i].mean_moves_left() > self.nodes[bi].mean_moves_left() {
                    bi = i;
                }
            }
            return bi as u32;
        }
        best
    }

    /// Add one evaluation along `path` (root first). `wdl_stm` is from the view of the side to
    /// move at the last node of the path; `moves_left` is the plies-to-end estimate there.
    pub fn backup(&mut self, path: &[u32], wdl_stm: [f32; 3], moves_left: f32, remove_vloss: bool) {
        // view of the player who moved into the leaf = opponent of the side to move there
        let (mut w, d, mut l) = (wdl_stm[2], wdl_stm[1], wdl_stm[0]);
        let mut m = moves_left;
        for &idx in path.iter().rev() {
            let n = &mut self.nodes[idx as usize];
            n.n += 1;
            n.w += w;
            n.d += d;
            n.m += m;
            if remove_vloss && n.vloss > 0 {
                n.vloss -= 1;
            }
            std::mem::swap(&mut w, &mut l);
            m += 1.0;
        }
    }

    /// Add virtual losses along a path (interactive batched search).
    pub fn add_vloss(&mut self, path: &[u32]) {
        for &idx in path {
            self.nodes[idx as usize].vloss += 1;
        }
    }

    /// Try to prove `idx` from its children's bounds. Returns true if it is (now) proven.
    fn try_prove(&mut self, idx: u32) -> bool {
        let node = self.nodes[idx as usize];
        if node.bound != UNKNOWN {
            return true;
        }
        if node.first_child == NONE {
            return false;
        }
        let mut all = true;
        let mut best = -2i32; // best result for the side to move at idx: +1 win, 0 draw, -1 loss
        for k in 0..node.n_children as usize {
            match self.nodes[node.first_child as usize + k].bound {
                WIN => {
                    best = 1;
                    break;
                }
                DRAW => best = best.max(0),
                LOSS => best = best.max(-1),
                _ => all = false,
            }
        }
        let bound = if best == 1 {
            LOSS
        } else if !all {
            return false;
        } else if best == 0 {
            DRAW
        } else {
            WIN
        };
        self.nodes[idx as usize].bound = bound;
        true
    }

    /// Propagate proven bounds from the end of `path` towards the root.
    pub fn propagate_bounds(&mut self, path: &[u32]) {
        for &idx in path.iter().rev() {
            if !self.try_prove(idx) {
                return;
            }
        }
    }

    /// Make child `child` the new root, keeping its subtree (copied depth-first into a fresh
    /// arena so children stay contiguous).
    pub fn reroot(&mut self, child: u32) {
        self.spare.clear();
        let mut root = self.nodes[child as usize];
        root.prior = 1.0;
        root.vloss = 0;
        self.spare.push(root);
        self.stack.clear();
        self.stack.push((child, 0));
        while let Some((old, new)) = self.stack.pop() {
            let n = self.nodes[old as usize];
            if n.first_child != NONE {
                let new_first = self.spare.len() as u32;
                for k in 0..n.n_children as u32 {
                    let mut c = self.nodes[(n.first_child + k) as usize];
                    c.vloss = 0;
                    c.flags &= !PENDING;
                    self.spare.push(c);
                }
                self.spare[new as usize].first_child = new_first;
                for k in 0..n.n_children as u32 {
                    self.stack.push((n.first_child + k, new_first + k));
                }
            }
        }
        std::mem::swap(&mut self.nodes, &mut self.spare);
    }

    /// Debug check of structural invariants (used in tests).
    pub fn check_invariants(&self) -> Result<(), String> {
        for (i, n) in self.nodes.iter().enumerate() {
            // proven nodes may receive exact visits without descending, so skip them
            if n.first_child != NONE && n.bound == UNKNOWN {
                let s: u32 = self.children(i as u32).iter().map(|c| c.n).sum();
                // a node's first visit is its own expansion (or exact evaluation)
                if n.n < s || n.n > s + 1 {
                    return Err(format!("node {i}: n={} Σchildren={}", n.n, s));
                }
            }
            if n.w < -1e-3 || n.d < -1e-3 || n.w + n.d > n.n as f32 + 1e-2 {
                return Err(format!("node {i}: bad stats w={} d={} n={}", n.w, n.d, n.n));
            }
            if n.vloss != 0 {
                return Err(format!("node {i}: vloss={}", n.vloss));
            }
        }
        Ok(())
    }
}
