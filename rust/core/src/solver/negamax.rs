use super::book::Book;
use super::tt::TransTable;
use crate::board::{column_mask, Board, COLUMN_ORDER, SIZE, WIDTH};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Score when the side to move wins with its next stone.
#[inline]
pub fn win_now_score(ply: usize) -> i32 {
    ((SIZE + 1 - ply) / 2) as i32
}

/// Score when the opponent wins with its next stone.
#[inline]
pub fn lose_next_score(ply: usize) -> i32 {
    -(((SIZE - ply) / 2) as i32)
}

// Transposition-table value byte: bit 7 = lower bound (else upper bound), low 7 bits = score+64.
#[inline]
fn enc_upper(s: i32) -> u8 {
    (s + 64) as u8
}
#[inline]
fn enc_lower(s: i32) -> u8 {
    ((s + 64) as u8) | 0x80
}
#[inline]
fn dec(v: u8) -> (bool, i32) {
    (v & 0x80 != 0, (v & 0x7F) as i32 - 64)
}

/// Small insertion-sorted list of candidate moves (cell bits) by heuristic score.
struct MoveSorter {
    moves: [(u64, u32); WIDTH],
    len: usize,
}

impl MoveSorter {
    #[inline]
    fn new() -> Self {
        MoveSorter { moves: [(0, 0); WIDTH], len: 0 }
    }
    /// Later additions win ties (columns are added in reverse priority order).
    #[inline]
    fn add(&mut self, mv: u64, score: u32) {
        let mut p = self.len;
        while p > 0 && self.moves[p - 1].1 > score {
            self.moves[p] = self.moves[p - 1];
            p -= 1;
        }
        self.moves[p] = (mv, score);
        self.len += 1;
    }
    #[inline]
    fn pop(&mut self) -> Option<u64> {
        if self.len == 0 {
            None
        } else {
            self.len -= 1;
            Some(self.moves[self.len].0)
        }
    }
}

/// A solver instance. Cheap to create; the transposition table (and optional book) are shared.
pub struct Solver {
    tt: Arc<TransTable>,
    book: Option<Arc<Book>>,
    stop: Option<Arc<AtomicBool>>,
    pub nodes: u64,
    /// Stop (interrupt) after this many nodes; 0 = unlimited.
    pub node_limit: u64,
    stopped: bool,
}

impl Solver {
    pub fn new(tt: Arc<TransTable>, book: Option<Arc<Book>>) -> Self {
        Solver { tt, book, stop: None, nodes: 0, node_limit: 0, stopped: false }
    }

    pub fn with_node_limit(mut self, limit: u64) -> Self {
        self.node_limit = limit;
        self
    }

    pub fn with_stop(mut self, stop: Arc<AtomicBool>) -> Self {
        self.stop = Some(stop);
        self
    }

    /// True if the last call was interrupted by the stop flag (its result is meaningless).
    pub fn was_stopped(&self) -> bool {
        self.stopped
    }

    /// Negamax with alpha-beta. Precondition: the side to move cannot win immediately and
    /// alpha < beta. Fail-soft: returns a bound when outside the window.
    fn negamax(&mut self, b: &Board, mut alpha: i32, mut beta: i32) -> i32 {
        self.nodes += 1;
        if self.nodes & 4095 == 0 {
            if let Some(s) = &self.stop {
                if s.load(Ordering::Relaxed) {
                    self.stopped = true;
                }
            }
            if self.node_limit > 0 && self.nodes >= self.node_limit {
                self.stopped = true;
            }
        }
        if self.stopped {
            return 0;
        }
        let ply = b.ply();
        let next = b.non_losing_moves();
        if next == 0 {
            return lose_next_score(ply);
        }
        if ply >= SIZE - 2 {
            return 0;
        }
        // The opponent cannot win on its next move, so we lose at the earliest two moves later.
        let min = -(((SIZE - 2 - ply) / 2) as i32);
        if alpha < min {
            alpha = min;
            if alpha >= beta {
                return alpha;
            }
        }
        // We cannot win immediately.
        let max = ((SIZE - 1 - ply) / 2) as i32;
        if beta > max {
            beta = max;
            if alpha >= beta {
                return beta;
            }
        }
        let key = b.canonical_key();
        if let Some(book) = &self.book {
            if ply as u32 <= book.max_ply {
                if let Some(s) = book.get_key(key) {
                    return s;
                }
            }
        }
        let v = self.tt.get(key);
        if v != 0 {
            let (lower, s) = dec(v);
            if lower {
                if alpha < s {
                    alpha = s;
                    if alpha >= beta {
                        return alpha;
                    }
                }
            } else if beta > s {
                beta = s;
                if alpha >= beta {
                    return beta;
                }
            }
        }
        let mut sorter = MoveSorter::new();
        for &col in COLUMN_ORDER.iter().rev() {
            let mv = next & column_mask(col);
            if mv != 0 {
                sorter.add(mv, b.move_score(mv));
            }
        }
        while let Some(mv) = sorter.pop() {
            let mut child = *b;
            child.play_bit(mv);
            let score = -self.negamax(&child, -beta, -alpha);
            if self.stopped {
                return 0;
            }
            if score >= beta {
                self.tt.put(key, enc_lower(score));
                return score;
            }
            if score > alpha {
                alpha = score;
            }
        }
        self.tt.put(key, enc_upper(alpha));
        alpha
    }

    /// Exact score (strong) or its sign only (weak: -1 / 0 / +1). Position must not be terminal.
    pub fn solve(&mut self, b: &Board, weak: bool) -> i32 {
        self.stopped = false;
        let ply = b.ply();
        if b.can_win_next() {
            let s = win_now_score(ply);
            return if weak { 1 } else { s };
        }
        if let Some(book) = &self.book {
            if let Some(s) = book.get(b) {
                return if weak { s.signum() } else { s };
            }
        }
        let (mut min, mut max) = if weak {
            (-1, 1)
        } else {
            (lose_next_score(ply), win_now_score(ply))
        };
        while min < max {
            let mut med = min + (max - min) / 2;
            if med <= 0 && min / 2 < med {
                med = min / 2;
            } else if med >= 0 && max / 2 > med {
                med = max / 2;
            }
            let r = self.negamax(b, med, med + 1);
            if self.stopped {
                return 0;
            }
            if r <= med {
                max = r;
            } else {
                min = r;
            }
        }
        if weak {
            min.signum()
        } else {
            min
        }
    }

    /// Score of every column (None if the column is full). Position must not be terminal.
    pub fn analyze(&mut self, b: &Board, weak: bool) -> [Option<i32>; WIDTH] {
        let mut out = [None; WIDTH];
        for (col, o) in out.iter_mut().enumerate() {
            if !b.can_play(col) {
                continue;
            }
            if b.is_winning_move(col) {
                *o = Some(if weak { 1 } else { win_now_score(b.ply()) });
                continue;
            }
            let child = b.after(col);
            if child.is_full() {
                *o = Some(0);
                continue;
            }
            let s = -self.solve(&child, weak);
            if self.stopped {
                return [None; WIDTH];
            }
            *o = Some(s);
        }
        out
    }

    /// Best column (ties broken centre-first) and its score.
    pub fn best_move(&mut self, b: &Board, weak: bool) -> Option<(usize, i32)> {
        let scores = self.analyze(b, weak);
        let mut best: Option<(usize, i32)> = None;
        for &col in COLUMN_ORDER.iter() {
            if let Some(s) = scores[col] {
                if best.map_or(true, |(_, bs)| s > bs) {
                    best = Some((col, s));
                }
            }
        }
        best
    }
}

/// Solve many positions in parallel with a shared table. Terminal positions get score 0.
pub fn solve_batch(
    pool: &rayon::ThreadPool,
    tt: &Arc<TransTable>,
    book: &Option<Arc<Book>>,
    boards: &[Board],
    weak: bool,
) -> Vec<i32> {
    pool.install(|| {
        boards
            .par_iter()
            .map(|b| {
                if b.is_terminal() {
                    return 0;
                }
                Solver::new(tt.clone(), book.clone()).solve(b, weak)
            })
            .collect()
    })
}

/// Per-column scores for many positions in parallel (`i8::MIN` marks full columns).
pub fn analyze_batch(
    pool: &rayon::ThreadPool,
    tt: &Arc<TransTable>,
    book: &Option<Arc<Book>>,
    boards: &[Board],
    weak: bool,
) -> Vec<[i8; WIDTH]> {
    pool.install(|| {
        boards
            .par_iter()
            .map(|b| {
                let mut out = [i8::MIN; WIDTH];
                if b.is_terminal() {
                    return out;
                }
                let r = Solver::new(tt.clone(), book.clone()).analyze(b, weak);
                for c in 0..WIDTH {
                    if let Some(s) = r[c] {
                        out[c] = s as i8;
                    }
                }
                out
            })
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// Plain minimax for verification on late positions (returns Pons-style exact scores).
    fn brute(b: &Board) -> i32 {
        let ply = b.ply();
        let mut best = i32::MIN;
        for col in 0..WIDTH {
            if !b.can_play(col) {
                continue;
            }
            if b.is_winning_move(col) {
                return win_now_score(ply);
            }
        }
        for col in 0..WIDTH {
            if !b.can_play(col) {
                continue;
            }
            let c = b.after(col);
            let s = if c.is_full() { 0 } else { -brute(&c) };
            best = best.max(s);
        }
        best
    }

    #[test]
    fn matches_brute_force_on_late_positions() {
        let tt = Arc::new(TransTable::new(20));
        let mut rng = Rng::new(99);
        let mut checked = 0;
        while checked < 300 {
            let mut b = Board::new();
            let target = 28 + rng.below(8) as usize;
            let mut ok = true;
            while b.ply() < target {
                let legal = b.legal_cols();
                let cols: Vec<usize> = (0..WIDTH).filter(|&c| legal & (1 << c) != 0).collect();
                let col = cols[rng.below(cols.len() as u32) as usize];
                b.play_col(col);
                if b.is_terminal() {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let expect = brute(&b);
            let mut s = Solver::new(tt.clone(), None);
            assert_eq!(s.solve(&b, false), expect, "\n{b}");
            assert_eq!(s.solve(&b, true), expect.signum(), "\n{b}");
            let a = s.analyze(&b, false);
            for col in 0..WIDTH {
                if let Some(v) = a[col] {
                    let c = b.after(col);
                    let e = if b.is_winning_move(col) {
                        win_now_score(b.ply())
                    } else if c.is_full() {
                        0
                    } else {
                        -brute(&c)
                    };
                    assert_eq!(v, e);
                }
            }
            checked += 1;
        }
    }

    #[test]
    fn known_positions() {
        // Pons' tutorial examples: positions from the test sets with their expected scores.
        let tt = Arc::new(TransTable::new(22));
        let mut s = Solver::new(tt, None);
        // End-easy positions are cheap; also check a couple of hand-made ones.
        let b = Board::from_moves("2252576253462244111563365343671351441", 1).unwrap();
        assert_eq!(s.solve(&b, false), -1);
        let b = Board::from_moves("7422341735647741166133573473242566", 1).unwrap();
        assert_eq!(s.solve(&b, false), 1);
    }
}
