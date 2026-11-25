//! Connect 4 bitboard (7 columns × 6 rows).
//!
//! Bit layout: `bit = col * H1 + row` with `H1 = HEIGHT + 1 = 7`; row 0 is the bottom row and
//! the extra (sentinel) bit on top of every column is always 0 in `mask`.
//! `pos` holds the stones of the **side to move**, `mask` holds all stones. Playing a move
//! flips perspective (`pos ^= mask`) and then adds the new stone to `mask`, so after the move
//! `pos` again contains the stones of the (new) side to move.
//!
//! `key = pos + mask` is unique per position. Each 7-bit column field of the key never carries
//! into the next column, so mirroring the columns of the key mirrors the position.

pub const WIDTH: usize = 7;
pub const HEIGHT: usize = 6;
pub const H1: usize = HEIGHT + 1;
pub const SIZE: usize = WIDTH * HEIGHT;

#[inline(always)]
pub const fn bottom_mask_col(col: usize) -> u64 {
    1u64 << (col * H1)
}
#[inline(always)]
pub const fn top_mask_col(col: usize) -> u64 {
    1u64 << (HEIGHT - 1 + col * H1)
}
#[inline(always)]
pub const fn column_mask(col: usize) -> u64 {
    ((1u64 << HEIGHT) - 1) << (col * H1)
}

const fn compute_bottom() -> u64 {
    let mut m = 0u64;
    let mut c = 0;
    while c < WIDTH {
        m |= bottom_mask_col(c);
        c += 1;
    }
    m
}

/// One bit at the bottom of every column.
pub const BOTTOM: u64 = compute_bottom();
/// All 42 playable cells.
pub const BOARD_MASK: u64 = BOTTOM * ((1u64 << HEIGHT) - 1);
/// Exploration order for move ordering: centre columns first.
pub const COLUMN_ORDER: [usize; WIDTH] = [3, 2, 4, 1, 5, 0, 6];

/// True if the stones in `p` contain four in a row.
#[inline]
pub fn has_four(p: u64) -> bool {
    // vertical
    let m = p & (p >> 1);
    if m & (m >> 2) != 0 {
        return true;
    }
    // horizontal
    let m = p & (p >> H1);
    if m & (m >> (2 * H1)) != 0 {
        return true;
    }
    // diagonal "\" (row decreases while column increases)
    let m = p & (p >> HEIGHT);
    if m & (m >> (2 * HEIGHT)) != 0 {
        return true;
    }
    // diagonal "/"
    let m = p & (p >> (H1 + 1));
    if m & (m >> (2 * (H1 + 1))) != 0 {
        return true;
    }
    false
}

/// Empty cells that would complete a four for the owner of `p` (whether or not they are
/// currently playable).
#[inline]
pub fn winning_cells_of(p: u64, mask: u64) -> u64 {
    // vertical: three stones directly below
    let mut r = (p << 1) & (p << 2) & (p << 3);
    // horizontal and both diagonals: for a direction with bit step `s`, a cell completes a four
    // if (+1,+2,+3), (-1,+1,+2), (-2,-1,+1) or (-3,-2,-1) steps away are all owned.
    for s in [H1, HEIGHT, H1 + 1] {
        let pair_up = (p << s) & (p << (2 * s)); // owned at -1 and -2 steps
        r |= pair_up & (p << (3 * s)); // -1,-2,-3
        r |= pair_up & (p >> s); // -2,-1,+1
        let pair_down = (p >> s) & (p >> (2 * s)); // owned at +1 and +2 steps
        r |= pair_down & (p << s); // -1,+1,+2
        r |= pair_down & (p >> (3 * s)); // +1,+2,+3
    }
    r & (BOARD_MASK ^ mask)
}

/// Mirror the columns of a bitboard (works for `pos`, `mask` and `key`).
#[inline]
pub fn mirror_bits(x: u64) -> u64 {
    let mut r = 0u64;
    let mut c = 0;
    while c < WIDTH {
        let col = (x >> (c * H1)) & 0x7F;
        r |= col << ((WIDTH - 1 - c) * H1);
        c += 1;
    }
    r
}

/// Board-level game result from the first player's point of view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    FirstWins,
    SecondWins,
    Draw,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Board {
    pub pos: u64,
    pub mask: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MoveError {
    BadChar(char),
    ColumnFull(usize),
    GameOver,
}

impl Board {
    #[inline]
    pub const fn new() -> Self {
        Board { pos: 0, mask: 0 }
    }

    #[inline]
    pub const fn from_parts(pos: u64, mask: u64) -> Self {
        Board { pos, mask }
    }

    /// Parse a move string. `base` is the value of the first column digit: 1 for Pons-style
    /// strings ("4453"), 0 for zero-based strings. Fails on illegal moves or moves after a win.
    pub fn from_moves(s: &str, base: u32) -> Result<Self, MoveError> {
        let mut b = Board::new();
        for ch in s.trim().chars() {
            let d = ch.to_digit(10).ok_or(MoveError::BadChar(ch))?;
            if d < base || (d - base) as usize >= WIDTH {
                return Err(MoveError::BadChar(ch));
            }
            let col = (d - base) as usize;
            if !b.can_play(col) {
                return Err(MoveError::ColumnFull(col));
            }
            if b.is_terminal() {
                return Err(MoveError::GameOver);
            }
            b.play_col(col);
        }
        Ok(b)
    }

    /// Number of stones on the board (= plies played).
    #[inline]
    pub fn ply(&self) -> usize {
        self.mask.count_ones() as usize
    }

    /// True if the side to move is the first player (an even number of stones on the board).
    #[inline]
    pub fn side_to_move_is_first(&self) -> bool {
        self.ply() % 2 == 0
    }

    #[inline]
    pub fn can_play(&self, col: usize) -> bool {
        self.mask & top_mask_col(col) == 0
    }

    /// Bitmap of the cells where a stone can be dropped now (one per non-full column).
    #[inline]
    pub fn possible(&self) -> u64 {
        (self.mask + BOTTOM) & BOARD_MASK
    }

    /// Bitmask over columns (bit c set if column c is playable).
    #[inline]
    pub fn legal_cols(&self) -> u8 {
        cols_of(self.possible())
    }

    /// The cell bit where a stone dropped in `col` would land (0 if the column is full).
    #[inline]
    pub fn move_bit(&self, col: usize) -> u64 {
        (self.mask + bottom_mask_col(col)) & column_mask(col)
    }

    #[inline]
    pub fn play_col(&mut self, col: usize) {
        debug_assert!(self.can_play(col));
        self.pos ^= self.mask;
        self.mask |= self.mask + bottom_mask_col(col);
    }

    /// Play a move given as a single cell bit (must be a `possible()` cell).
    #[inline]
    pub fn play_bit(&mut self, bit: u64) {
        self.pos ^= self.mask;
        self.mask |= bit;
    }

    #[inline]
    pub fn after(&self, col: usize) -> Board {
        let mut b = *self;
        b.play_col(col);
        b
    }

    /// Empty cells that would complete a four for the side to move.
    #[inline]
    pub fn winning_cells(&self) -> u64 {
        winning_cells_of(self.pos, self.mask)
    }

    /// Empty cells that would complete a four for the opponent.
    #[inline]
    pub fn opponent_winning_cells(&self) -> u64 {
        winning_cells_of(self.pos ^ self.mask, self.mask)
    }

    #[inline]
    pub fn is_winning_move(&self, col: usize) -> bool {
        self.winning_cells() & self.possible() & column_mask(col) != 0
    }

    /// True if the side to move can win immediately.
    #[inline]
    pub fn can_win_next(&self) -> bool {
        self.winning_cells() & self.possible() != 0
    }

    /// Playable cells that do not let the opponent win on the next move. Assumes the side to
    /// move cannot win immediately. Returns 0 if every move loses within two plies.
    pub fn non_losing_moves(&self) -> u64 {
        let mut possible = self.possible();
        let opp_win = self.opponent_winning_cells();
        let forced = possible & opp_win;
        if forced != 0 {
            if forced & (forced - 1) != 0 {
                return 0; // two immediate threats: cannot block both
            }
            possible = forced;
        }
        // never play directly below an opponent winning cell
        possible & !(opp_win >> 1)
    }

    /// Move-ordering heuristic: number of winning cells the side to move would own after
    /// playing `bit`.
    #[inline]
    pub fn move_score(&self, bit: u64) -> u32 {
        winning_cells_of(self.pos | bit, self.mask).count_ones()
    }

    /// True if the player who made the last move has four in a row.
    #[inline]
    pub fn last_mover_won(&self) -> bool {
        has_four(self.pos ^ self.mask)
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.ply() == SIZE
    }

    #[inline]
    pub fn is_terminal(&self) -> bool {
        self.last_mover_won() || self.is_full()
    }

    /// Result if the position is terminal.
    pub fn outcome(&self) -> Option<Outcome> {
        if self.last_mover_won() {
            // the last mover is the side NOT to move now
            Some(if self.side_to_move_is_first() { Outcome::SecondWins } else { Outcome::FirstWins })
        } else if self.is_full() {
            Some(Outcome::Draw)
        } else {
            None
        }
    }

    #[inline]
    pub fn key(&self) -> u64 {
        self.pos + self.mask
    }

    #[inline]
    pub fn mirror(&self) -> Board {
        Board { pos: mirror_bits(self.pos), mask: mirror_bits(self.mask) }
    }

    /// Canonical orientation under left-right mirroring: the orientation with the smaller key.
    /// Returns the board and whether it was mirrored.
    #[inline]
    pub fn canonical(&self) -> (Board, bool) {
        let m = self.mirror();
        if m.key() < self.key() {
            (m, true)
        } else {
            (*self, false)
        }
    }

    #[inline]
    pub fn canonical_key(&self) -> u64 {
        let k = self.key();
        k.min(mirror_bits(k))
    }

    #[inline]
    pub fn height(&self, col: usize) -> usize {
        (self.mask & column_mask(col)).count_ones() as usize
    }

    /// Cell content: +1 side to move, -1 opponent, 0 empty.
    #[inline]
    pub fn cell(&self, row: usize, col: usize) -> i8 {
        let bit = 1u64 << (col * H1 + row);
        if self.mask & bit == 0 {
            0
        } else if self.pos & bit != 0 {
            1
        } else {
            -1
        }
    }

    /// Stones of the first player.
    #[inline]
    pub fn first_player_stones(&self) -> u64 {
        if self.side_to_move_is_first() {
            self.pos
        } else {
            self.pos ^ self.mask
        }
    }

    /// Write the 5 input planes (`NUM_PLANES × 6 × 7`, row 0 = bottom) used by the networks:
    /// mine, theirs, playable landing cells, side-to-move-is-first (constant), ones (constant).
    pub fn encode_planes(&self, out: &mut [f32]) {
        debug_assert!(out.len() >= NUM_PLANES * SIZE);
        let possible = self.possible();
        let first = if self.side_to_move_is_first() { 1.0 } else { 0.0 };
        for row in 0..HEIGHT {
            for col in 0..WIDTH {
                let bit = 1u64 << (col * H1 + row);
                let i = row * WIDTH + col;
                let occ = self.mask & bit != 0;
                let mine = self.pos & bit != 0;
                out[i] = (occ && mine) as u8 as f32;
                out[SIZE + i] = (occ && !mine) as u8 as f32;
                out[2 * SIZE + i] = (possible & bit != 0) as u8 as f32;
                out[3 * SIZE + i] = first;
                out[4 * SIZE + i] = 1.0;
            }
        }
    }
}

/// Number of network input planes produced by [`Board::encode_planes`].
pub const NUM_PLANES: usize = 5;

/// Column bitmask (bit c) of the columns touched by a cell bitmap.
#[inline]
pub fn cols_of(cells: u64) -> u8 {
    let mut r = 0u8;
    let mut c = 0;
    while c < WIDTH {
        if cells & column_mask(c) != 0 {
            r |= 1 << c;
        }
        c += 1;
    }
    r
}

impl std::fmt::Display for Board {
    /// First player = 'X', second player = 'O', top row first.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let first = self.first_player_stones();
        for row in (0..HEIGHT).rev() {
            for col in 0..WIDTH {
                let bit = 1u64 << (col * H1 + row);
                let ch = if self.mask & bit == 0 {
                    '.'
                } else if first & bit != 0 {
                    'X'
                } else {
                    'O'
                };
                write!(f, "{ch}")?;
                if col + 1 < WIDTH {
                    write!(f, " ")?;
                }
            }
            writeln!(f)?;
        }
        write!(f, "1 2 3 4 5 6 7")
    }
}

/// Count distinct positions reachable after exactly `n` plies, for n = 0..=depth (positions
/// in which the game already ended are counted but not expanded). Matches OEIS A212693.
pub fn perft_distinct(start: Board, depth: usize) -> Vec<u64> {
    use rustc_hash::FxHashSet;
    let mut counts = vec![1u64];
    let mut layer: FxHashSet<(u64, u64)> = FxHashSet::default();
    layer.insert((start.pos, start.mask));
    for _ in 0..depth {
        let mut next: FxHashSet<(u64, u64)> = FxHashSet::default();
        for &(pos, mask) in layer.iter() {
            let b = Board { pos, mask };
            if b.is_terminal() {
                continue;
            }
            for col in 0..WIDTH {
                if b.can_play(col) {
                    let c = b.after(col);
                    next.insert((c.pos, c.mask));
                }
            }
        }
        counts.push(next.len() as u64);
        layer = next;
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// Naive 6×7 array reference implementation.
    #[derive(Clone)]
    struct Naive {
        cells: [[i8; WIDTH]; HEIGHT], // 1 first player, 2 second player
        ply: usize,
    }

    impl Naive {
        fn new() -> Self {
            Naive { cells: [[0; WIDTH]; HEIGHT], ply: 0 }
        }
        fn height(&self, c: usize) -> usize {
            (0..HEIGHT).filter(|&r| self.cells[r][c] != 0).count()
        }
        fn play(&mut self, c: usize) -> (usize, usize) {
            let r = self.height(c);
            self.cells[r][c] = if self.ply % 2 == 0 { 1 } else { 2 };
            self.ply += 1;
            (r, c)
        }
        fn wins_at(&self, r: usize, c: usize) -> bool {
            let p = self.cells[r][c];
            for (dr, dc) in [(0i32, 1i32), (1, 0), (1, 1), (1, -1)] {
                let mut n = 1;
                for s in [-1i32, 1] {
                    let (mut rr, mut cc) = (r as i32 + s * dr, c as i32 + s * dc);
                    while rr >= 0
                        && rr < HEIGHT as i32
                        && cc >= 0
                        && cc < WIDTH as i32
                        && self.cells[rr as usize][cc as usize] == p
                    {
                        n += 1;
                        rr += s * dr;
                        cc += s * dc;
                    }
                }
                if n >= 4 {
                    return true;
                }
            }
            false
        }
        /// Would a stone of `player` at (r,c) make four?
        fn would_win(&self, r: usize, c: usize, player: i8) -> bool {
            let mut t = self.clone();
            t.cells[r][c] = player;
            t.wins_at(r, c)
        }
    }

    #[test]
    fn constants() {
        assert_eq!(BOARD_MASK.count_ones(), 42);
        assert_eq!(BOTTOM.count_ones(), 7);
        for c in 0..WIDTH {
            assert_eq!(column_mask(c).count_ones(), 6);
            assert_eq!(column_mask(c) & top_mask_col(c), top_mask_col(c));
        }
    }

    #[test]
    fn random_games_match_naive() {
        let mut rng = Rng::new(12345);
        for _game in 0..20_000 {
            let mut b = Board::new();
            let mut n = Naive::new();
            loop {
                let legal = b.legal_cols();
                assert_eq!(legal.count_ones() as usize, (0..WIDTH).filter(|&c| n.height(c) < HEIGHT).count());
                // winning cells vs naive
                let me: i8 = if n.ply % 2 == 0 { 1 } else { 2 };
                let opp: i8 = 3 - me;
                for r in 0..HEIGHT {
                    for c in 0..WIDTH {
                        let bit = 1u64 << (c * H1 + r);
                        let empty = n.cells[r][c] == 0;
                        let wm = empty && n.would_win(r, c, me);
                        let wo = empty && n.would_win(r, c, opp);
                        assert_eq!(b.winning_cells() & bit != 0, wm);
                        assert_eq!(b.opponent_winning_cells() & bit != 0, wo);
                        // cell content
                        let expect = match n.cells[r][c] {
                            0 => 0,
                            x if x == me => 1,
                            _ => -1,
                        };
                        assert_eq!(b.cell(r, c), expect);
                    }
                }
                // mirror / canonical invariants
                let m = b.mirror();
                assert_eq!(m.mirror(), b);
                assert_eq!(mirror_bits(b.key()), m.key());
                assert_eq!(b.canonical_key(), m.canonical_key());
                assert_eq!(b.canonical().0.key(), b.canonical_key());
                // pick a random legal move
                let cols: Vec<usize> = (0..WIDTH).filter(|&c| legal & (1 << c) != 0).collect();
                let col = cols[rng.below(cols.len() as u32) as usize];
                let win_pred = b.is_winning_move(col);
                let (r, c) = n.play(col);
                b.play_col(col);
                let won = n.wins_at(r, c);
                assert_eq!(win_pred, won);
                assert_eq!(b.last_mover_won(), won);
                if won {
                    let o = b.outcome().unwrap();
                    assert_eq!(o, if n.ply % 2 == 1 { Outcome::FirstWins } else { Outcome::SecondWins });
                    break;
                }
                if n.ply == SIZE {
                    assert_eq!(b.outcome(), Some(Outcome::Draw));
                    break;
                }
                assert!(b.outcome().is_none());
            }
        }
    }

    #[test]
    fn non_losing_moves_are_sound() {
        // Every move excluded by non_losing_moves must allow an immediate opponent win, and if it
        // returns 0 then every legal move loses immediately.
        let mut rng = Rng::new(7);
        for _ in 0..20_000 {
            let mut b = Board::new();
            for _ in 0..(rng.below(30) as usize) {
                let legal = b.legal_cols();
                let cols: Vec<usize> = (0..WIDTH).filter(|&c| legal & (1 << c) != 0).collect();
                let col = cols[rng.below(cols.len() as u32) as usize];
                b.play_col(col);
                if b.is_terminal() {
                    break;
                }
            }
            if b.is_terminal() || b.can_win_next() {
                continue;
            }
            let nl = b.non_losing_moves();
            for col in 0..WIDTH {
                if !b.can_play(col) {
                    continue;
                }
                let child = b.after(col);
                let opp_can_win = !child.is_full() && child.can_win_next();
                let allowed = nl & column_mask(col) != 0;
                if !allowed {
                    assert!(opp_can_win, "pruned a safe move\n{b}\ncol {col}");
                } else {
                    assert!(!opp_can_win, "kept a losing move\n{b}\ncol {col}");
                }
            }
        }
    }

    #[test]
    fn parse_and_display() {
        let b = Board::from_moves("4453", 1).unwrap();
        assert_eq!(b.ply(), 4);
        assert!(b.side_to_move_is_first());
        assert_eq!(b.height(3), 2);
        assert!(Board::from_moves("1111111", 1).is_err());
        let s = format!("{b}");
        assert!(s.contains('X') && s.contains('O'));
        // vertical win then extra move is rejected
        assert!(Board::from_moves("1212121", 1).is_ok());
        assert!(Board::from_moves("12121213", 1).is_err());
    }

    #[test]
    fn perft_matches_oeis() {
        let c = perft_distinct(Board::new(), 8);
        assert_eq!(c, vec![1, 7, 49, 238, 1120, 4263, 16422, 54859, 184275]);
    }

    #[test]
    fn planes_encoding() {
        let b = Board::from_moves("44", 1).unwrap();
        let mut planes = vec![0f32; NUM_PLANES * SIZE];
        b.encode_planes(&mut planes);
        // side to move = first player; its stone at (0,3); opponent at (1,3)
        assert_eq!(planes[3], 1.0);
        assert_eq!(planes[SIZE + WIDTH + 3], 1.0);
        // playable: (2,3) and row 0 elsewhere
        assert_eq!(planes[2 * SIZE + 2 * WIDTH + 3], 1.0);
        assert_eq!(planes[2 * SIZE], 1.0);
        assert_eq!(planes[3 * SIZE], 1.0);
        let total_playable: f32 = planes[2 * SIZE..3 * SIZE].iter().sum();
        assert_eq!(total_playable, 7.0);
    }
}
