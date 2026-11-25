//! PUCT Monte-Carlo tree search with W/D/L statistics, MCTS-Solver bounds and exact
//! rule-based tactics.
//!
//! Perspective conventions (the most common source of AlphaZero bugs):
//! * A node's statistics (`w`, `d`, `bound`) are from the view of the player who made the move
//!   INTO that node (= the side to move at its parent). The parent therefore selects the child
//!   with the highest value directly.
//! * Network evaluations (`NnEval::wdl`) are from the view of the side to move AT the evaluated
//!   position; [`Tree::backup`] flips them when adding them to the leaf.

mod node;
mod params;
mod search;
mod tree;

pub use node::*;
pub use params::*;
pub use search::*;
pub use tree::*;
