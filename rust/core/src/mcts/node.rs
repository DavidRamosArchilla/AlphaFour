pub const NONE: u32 = u32::MAX;

/// Bounds, from the view of the player who moved into the node.
pub const UNKNOWN: u8 = 0;
pub const WIN: u8 = 1;
pub const DRAW: u8 = 2;
pub const LOSS: u8 = 3;

/// Node flags.
pub const TERMINAL: u8 = 1; // game over at this node (four in a row or full board)
pub const EXACT: u8 = 2; // value known exactly (terminal or proven by tactics): never needs the net
pub const PENDING: u8 = 4; // waiting for a network evaluation (interactive search)

/// 32-byte tree node; children of a node are stored contiguously.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub prior: f32,
    pub n: u32,
    /// Σ win probability (mover-into view).
    pub w: f32,
    /// Σ draw probability.
    pub d: f32,
    /// Σ plies-to-end estimates.
    pub m: f32,
    pub first_child: u32,
    pub vloss: u16,
    pub mv: u8,
    pub n_children: u8,
    pub bound: u8,
    pub flags: u8,
    pub _pad: [u8; 2],
}

const _: () = assert!(std::mem::size_of::<Node>() == 32);

impl Node {
    #[inline]
    pub fn new(mv: u8, prior: f32) -> Self {
        Node { prior, n: 0, w: 0.0, d: 0.0, m: 0.0, first_child: NONE, vloss: 0, mv, n_children: 0, bound: UNKNOWN, flags: 0, _pad: [0; 2] }
    }

    #[inline]
    pub fn is_expanded(&self) -> bool {
        self.first_child != NONE
    }

    #[inline]
    pub fn is_exact(&self) -> bool {
        self.flags & EXACT != 0
    }

    /// Mean value in [-1, 1] from the mover-into view, counting virtual losses.
    #[inline]
    pub fn q(&self) -> f32 {
        let n = self.n + self.vloss as u32;
        if n == 0 {
            0.0
        } else {
            (2.0 * self.w + self.d) / n as f32 - 1.0
        }
    }

    /// Exact value of a bound in [-1, 1] (mover-into view).
    #[inline]
    pub fn bound_value(&self) -> f32 {
        match self.bound {
            WIN => 1.0,
            LOSS => -1.0,
            _ => 0.0,
        }
    }

    /// Mean plies-to-end estimate.
    #[inline]
    pub fn mean_moves_left(&self) -> f32 {
        if self.n == 0 {
            0.0
        } else {
            self.m / self.n as f32
        }
    }
}
