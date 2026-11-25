//! Opening book: exact scores of canonical positions, sorted by key for binary search.
//! File format (little endian): b"AF4B", u32 version, u32 max_ply, u64 count, count × u64 keys,
//! count × i8 scores.

use crate::board::Board;
use std::io::{Read, Write};

#[derive(Default, Clone)]
pub struct Book {
    keys: Vec<u64>,
    scores: Vec<i8>,
    pub max_ply: u32,
}

impl Book {
    /// Build from (canonical key, score) pairs (any order; duplicates keep the first).
    pub fn from_entries(mut entries: Vec<(u64, i8)>, max_ply: u32) -> Self {
        entries.sort_unstable_by_key(|e| e.0);
        entries.dedup_by_key(|e| e.0);
        Book { keys: entries.iter().map(|e| e.0).collect(), scores: entries.iter().map(|e| e.1).collect(), max_ply }
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    #[inline]
    pub fn get_key(&self, canonical_key: u64) -> Option<i32> {
        self.keys.binary_search(&canonical_key).ok().map(|i| self.scores[i] as i32)
    }

    #[inline]
    pub fn get(&self, b: &Board) -> Option<i32> {
        if b.ply() as u32 > self.max_ply {
            return None;
        }
        self.get_key(b.canonical_key())
    }

    pub fn entries(&self) -> impl Iterator<Item = (u64, i8)> + '_ {
        self.keys.iter().cloned().zip(self.scores.iter().cloned())
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        f.write_all(b"AF4B")?;
        f.write_all(&1u32.to_le_bytes())?;
        f.write_all(&self.max_ply.to_le_bytes())?;
        f.write_all(&(self.keys.len() as u64).to_le_bytes())?;
        for k in &self.keys {
            f.write_all(&k.to_le_bytes())?;
        }
        let bytes: Vec<u8> = self.scores.iter().map(|&s| s as u8).collect();
        f.write_all(&bytes)?;
        f.flush()
    }

    pub fn load(path: &str) -> std::io::Result<Self> {
        let mut data = Vec::new();
        std::fs::File::open(path)?.read_to_end(&mut data)?;
        Self::from_bytes(&data)
    }

    pub fn from_bytes(data: &[u8]) -> std::io::Result<Self> {
        let bad = || std::io::Error::new(std::io::ErrorKind::InvalidData, "bad book file");
        if data.len() < 20 || &data[0..4] != b"AF4B" {
            return Err(bad());
        }
        let max_ply = u32::from_le_bytes(data[8..12].try_into().unwrap());
        let n = u64::from_le_bytes(data[12..20].try_into().unwrap()) as usize;
        if data.len() != 20 + n * 9 {
            return Err(bad());
        }
        let mut keys = Vec::with_capacity(n);
        for i in 0..n {
            let o = 20 + 8 * i;
            keys.push(u64::from_le_bytes(data[o..o + 8].try_into().unwrap()));
        }
        let scores = data[20 + 8 * n..].iter().map(|&b| b as i8).collect();
        Ok(Book { keys, scores, max_ply })
    }
}
