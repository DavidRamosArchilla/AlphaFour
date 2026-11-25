//! Fixed-size binary records exchanged with Python (viewed as numpy structured dtypes).
//! Layouts are part of the on-disk format: change `RECORD_VERSION` when editing them.

use bytemuck::{Pod, Zeroable};

pub const RECORD_VERSION: u32 = 1;

/// Sample flags.
pub mod flags {
    /// Position was searched with the full (noised) budget; policy target is valid.
    pub const FULL: u8 = 1;
    /// Root was proven (exact value) when the move was chosen.
    pub const PROVEN: u8 = 2;
    /// The game was adjudicated from a proven position (moves_left is an estimate).
    pub const ADJUDICATED: u8 = 4;
    /// `opp_visits` holds the next position's search visits.
    pub const HAS_OPP: u8 = 8;
    /// Only one non-losing move was available.
    pub const FORCED: u8 = 16;
}

/// One training sample (a searched position), 64 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Sample {
    /// Side-to-move stones (bitboard).
    pub pos: u64,
    /// All stones (bitboard).
    pub mask: u64,
    /// Root child visit counts per column (policy target).
    pub visits: [u16; 7],
    /// Visit counts of the opponent's next search (auxiliary target), if HAS_OPP.
    pub opp_visits: [u16; 7],
    /// Root W/D/L from the side to move's view, fixed point (x / 65535).
    pub search_wdl: [u16; 3],
    /// Final result from the side to move's view: +1 win, 0 draw, -1 loss.
    pub outcome: i8,
    /// Plies from this position to the end of the game.
    pub moves_left: u8,
    pub ply: u8,
    pub flags: u8,
    pub _pad: [u8; 2],
    pub model_version: u32,
    /// Game sequence number within the producing engine (ties samples to `GameRecord`).
    pub game_seq: u32,
}

/// One finished game, 64 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GameRecord {
    pub game_seq: u64,
    pub version_start: u32,
    pub version_end: u32,
    pub n_plies: u8,
    /// Number of random-prefix plies at the start.
    pub prefix_plies: u8,
    /// Result from the first player's view: +1 first wins, 0 draw, -1 second wins.
    pub result: i8,
    pub flags: u8,
    /// Zero-based columns played.
    pub moves: [u8; 42],
    pub _pad: [u8; 2],
}

impl Default for GameRecord {
    fn default() -> Self {
        Zeroable::zeroed()
    }
}

const _: () = assert!(std::mem::size_of::<Sample>() == 64);
const _: () = assert!(std::mem::size_of::<GameRecord>() == 64);

/// Field name → (byte offset, size) for cross-checking the numpy dtypes from Python.
pub fn sample_layout() -> Vec<(&'static str, usize, usize)> {
    let s = Sample::default();
    let base = &s as *const Sample as usize;
    macro_rules! f {
        ($name:ident) => {
            (stringify!($name), &s.$name as *const _ as usize - base, std::mem::size_of_val(&s.$name))
        };
    }
    vec![
        f!(pos),
        f!(mask),
        f!(visits),
        f!(opp_visits),
        f!(search_wdl),
        f!(outcome),
        f!(moves_left),
        f!(ply),
        f!(flags),
        f!(model_version),
        f!(game_seq),
    ]
}

pub fn game_layout() -> Vec<(&'static str, usize, usize)> {
    let g = GameRecord::default();
    let base = &g as *const GameRecord as usize;
    macro_rules! f {
        ($name:ident) => {
            (stringify!($name), &g.$name as *const _ as usize - base, std::mem::size_of_val(&g.$name))
        };
    }
    vec![
        f!(game_seq),
        f!(version_start),
        f!(version_end),
        f!(n_plies),
        f!(prefix_plies),
        f!(result),
        f!(flags),
        f!(moves),
    ]
}
