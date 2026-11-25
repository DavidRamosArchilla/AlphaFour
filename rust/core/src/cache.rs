//! Network evaluation cache keyed by canonical position key.
//!
//! Direct-mapped, 32-byte entries. Entries are tagged with a generation number so a model swap
//! invalidates the whole table in O(1). Concurrency is handled by phase separation: during the
//! parallel phase of an engine step the cache is only read (`&NnCache`), inserts happen in the
//! sequential phase (`&mut NnCache`).

/// Network output for one position, in the orientation in which it was evaluated.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NnEval {
    /// Probabilities over the 7 columns (softmax of the logits over all columns).
    pub policy: [f32; 7],
    /// Win / draw / loss probabilities from the side to move's view.
    pub wdl: [f32; 3],
    /// Predicted plies until the end of the game.
    pub moves_left: f32,
}

impl NnEval {
    /// Build from one row of network output: 7 policy logits, 3 WDL probabilities, moves left.
    pub fn from_row(row: &[f32]) -> Self {
        let mut policy = [0f32; 7];
        let m = row[..7].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0;
        for i in 0..7 {
            let e = if row[i].is_finite() { (row[i] - m).exp() } else { 0.0 };
            policy[i] = e;
            s += e;
        }
        if s > 0.0 && s.is_finite() {
            policy.iter_mut().for_each(|p| *p /= s);
        } else {
            policy = [1.0 / 7.0; 7];
        }
        let mut wdl = [row[7].max(0.0), row[8].max(0.0), row[9].max(0.0)];
        let t: f32 = wdl.iter().sum();
        if t > 0.0 && t.is_finite() {
            wdl.iter_mut().for_each(|v| *v /= t);
        } else {
            wdl = [1.0 / 3.0; 3];
        }
        NnEval { policy, wdl, moves_left: row[10].clamp(0.0, 42.0) }
    }

    /// Mirror the policy (columns reversed).
    #[inline]
    pub fn mirrored(&self) -> Self {
        let mut e = *self;
        e.policy.reverse();
        e
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Entry {
    tag: u64,
    policy: [u16; 7],
    wdl: [u16; 3],
    ml: u16,
    _pad: u16,
}

const _: () = assert!(std::mem::size_of::<Entry>() == 32);

pub struct NnCache {
    entries: Vec<Entry>,
    shift: u32,
    generation: u64,
    pub hits: u64,
    pub inserts: u64,
}

#[inline]
fn q16(x: f32) -> u16 {
    (x.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
}
#[inline]
fn dq16(x: u16) -> f32 {
    x as f32 / 65535.0
}

impl NnCache {
    /// `log2` = 0 disables the cache.
    pub fn new(log2: u32) -> Self {
        let n = if log2 == 0 { 0 } else { 1usize << log2 };
        NnCache {
            entries: vec![Entry::default(); n],
            shift: 64 - log2.max(1),
            generation: 1,
            hits: 0,
            inserts: 0,
        }
    }

    #[inline]
    pub fn enabled(&self) -> bool {
        !self.entries.is_empty()
    }

    /// Invalidate everything (call when the network weights change).
    pub fn bump_generation(&mut self) {
        self.generation += 1;
        if self.generation >= 255 {
            self.entries.iter_mut().for_each(|e| *e = Entry::default());
            self.generation = 1;
        }
    }

    #[inline]
    fn index(&self, key: u64) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize
    }

    #[inline]
    fn tag(&self, key: u64) -> u64 {
        key | (self.generation << 56)
    }

    /// Look up a canonical key.
    #[inline]
    pub fn get(&self, key: u64) -> Option<NnEval> {
        if self.entries.is_empty() {
            return None;
        }
        let e = &self.entries[self.index(key)];
        if e.tag != self.tag(key) {
            return None;
        }
        let mut policy = [0f32; 7];
        for i in 0..7 {
            policy[i] = dq16(e.policy[i]);
        }
        Some(NnEval {
            policy,
            wdl: [dq16(e.wdl[0]), dq16(e.wdl[1]), dq16(e.wdl[2])],
            moves_left: e.ml as f32 / 1000.0,
        })
    }

    #[inline]
    pub fn insert(&mut self, key: u64, ev: &NnEval) {
        if self.entries.is_empty() {
            return;
        }
        let idx = self.index(key);
        let tag = self.tag(key);
        let mut e = Entry { tag, ..Default::default() };
        for i in 0..7 {
            e.policy[i] = q16(ev.policy[i]);
        }
        for i in 0..3 {
            e.wdl[i] = q16(ev.wdl[i]);
        }
        e.ml = (ev.moves_left.clamp(0.0, 42.0) * 1000.0) as u16;
        self.entries[idx] = e;
        self.inserts += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_generation() {
        let mut c = NnCache::new(10);
        let ev = NnEval::from_row(&[0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 0.0, 0.5, 0.25, 0.25, 12.5]);
        c.insert(42, &ev);
        let g = c.get(42).unwrap();
        for i in 0..7 {
            assert!((g.policy[i] - ev.policy[i]).abs() < 1e-4);
        }
        assert!((g.moves_left - 12.5).abs() < 1e-2);
        assert!(c.get(43).is_none());
        c.bump_generation();
        assert!(c.get(42).is_none());
    }
}
