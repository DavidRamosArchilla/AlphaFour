//! Lock-free transposition table shared between threads. Each slot is one `AtomicU64` holding
//! `(key << 8) | value`; the key (< 2^49) is stored in full, so there are no false positives and
//! no torn reads. Value 0 means "empty".

use std::sync::atomic::{AtomicU64, Ordering};

pub struct TransTable {
    entries: Vec<AtomicU64>,
    shift: u32,
}

impl TransTable {
    pub fn new(log2: u32) -> Self {
        let log2 = log2.clamp(10, 32);
        let mut v = Vec::with_capacity(1usize << log2);
        v.resize_with(1usize << log2, || AtomicU64::new(0));
        TransTable { entries: v, shift: 64 - log2 }
    }

    #[inline]
    fn index(&self, key: u64) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize
    }

    /// Returns the stored value byte or 0.
    #[inline]
    pub fn get(&self, key: u64) -> u8 {
        let e = self.entries[self.index(key)].load(Ordering::Relaxed);
        if e >> 8 == key {
            (e & 0xFF) as u8
        } else {
            0
        }
    }

    #[inline]
    pub fn put(&self, key: u64, val: u8) {
        debug_assert!(val != 0);
        self.entries[self.index(key)].store((key << 8) | val as u64, Ordering::Relaxed);
    }

    pub fn clear(&self) {
        for e in &self.entries {
            e.store(0, Ordering::Relaxed);
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
