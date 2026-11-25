//! Batched engines driven from Python (or JS): self-play, position analysis and interactive
//! single-game search. They share one protocol: the engine writes the canonical positions it
//! needs evaluated as (pos, mask) i64 pairs; the caller answers with `NN_OUT` floats per row:
//! 7 policy logits, 3 W/D/L probabilities (side to move), 1 predicted plies-to-end.

mod analysis;
mod searcher;
mod selfplay;

pub use analysis::*;
pub use searcher::*;
pub use selfplay::*;

use crate::mcts::Request;
use rustc_hash::FxHashMap;

/// Floats per network output row.
pub const NN_OUT: usize = 11;

/// Deduplicate the requests of a group into `out` (canonical (pos, mask) pairs); stores each
/// requester's row index and the unique keys (for cache inserts). Returns the number of rows.
pub(crate) fn dedup_requests<'a, I>(reqs: I, keys: &mut Vec<u64>, out: &mut [i64]) -> usize
where
    I: Iterator<Item = (&'a Option<Request>, &'a mut Option<usize>)>,
{
    let mut map: FxHashMap<u64, usize> = FxHashMap::default();
    keys.clear();
    for (req, idx) in reqs {
        *idx = None;
        if let Some(r) = req {
            let i = match map.get(&r.key) {
                Some(&i) => i,
                None => {
                    let i = keys.len();
                    assert!(2 * i + 1 < out.len(), "output buffer too small for requests");
                    keys.push(r.key);
                    out[2 * i] = r.board.pos as i64;
                    out[2 * i + 1] = r.board.mask as i64;
                    map.insert(r.key, i);
                    i
                }
            };
            *idx = Some(i);
        }
    }
    keys.len()
}
