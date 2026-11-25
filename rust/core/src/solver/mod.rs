//! Exact Connect 4 solver (negamax alpha-beta with null-window bisection, transposition table,
//! threat-based move ordering and anticipation of immediate losses). Written from the algorithm
//! descriptions in Pascal Pons' tutorial (blog.gamesolver.org); no code was copied.
//!
//! Score convention (side to move): positive = win, `22 - k` when winning with one's k-th stone;
//! 0 = draw; negative = loss. The empty board scores +1 (first player wins with the 21st stone).

pub mod book;
mod negamax;
pub mod tt;

pub use book::Book;
pub use negamax::*;
pub use tt::TransTable;
