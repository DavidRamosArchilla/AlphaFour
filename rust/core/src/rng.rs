//! Small deterministic RNG (xoshiro256** seeded with SplitMix64) plus the samplers the search
//! needs (uniform, gamma, Dirichlet). Kept in-house so results are reproducible across platforms
//! and crate versions.

#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
}

#[inline]
pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Mix two values into a seed (used to derive per-game streams).
#[inline]
pub fn mix_seed(a: u64, b: u64) -> u64 {
    let mut s = a ^ b.wrapping_mul(0xD1B5_4A32_D192_ED03);
    splitmix64(&mut s)
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut st = seed;
        let s = [splitmix64(&mut st), splitmix64(&mut st), splitmix64(&mut st), splitmix64(&mut st)];
        Rng { s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform in [0, 1).
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / (1u32 << 24) as f32)
    }

    /// Uniform integer in [0, n) (Lemire's multiply-shift; negligible bias for small n).
    #[inline]
    pub fn below(&mut self, n: u32) -> u32 {
        debug_assert!(n > 0);
        (((self.next_u64() >> 32) * n as u64) >> 32) as u32
    }

    /// Standard normal (Box-Muller).
    pub fn normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-300);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Gamma(alpha, 1) via Marsaglia-Tsang (with the alpha < 1 boost).
    pub fn gamma(&mut self, alpha: f64) -> f64 {
        if alpha < 1.0 {
            let u = self.next_f64().max(1e-300);
            return self.gamma(alpha + 1.0) * u.powf(1.0 / alpha);
        }
        let d = alpha - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let mut x;
            let mut v;
            loop {
                x = self.normal();
                v = 1.0 + c * x;
                if v > 0.0 {
                    break;
                }
            }
            v = v * v * v;
            let u = self.next_f64();
            if u < 1.0 - 0.0331 * x * x * x * x {
                return d * v;
            }
            if u.max(1e-300).ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
                return d * v;
            }
        }
    }

    /// Fill `out` with a symmetric Dirichlet(alpha) sample.
    pub fn dirichlet(&mut self, alpha: f64, out: &mut [f32]) {
        let mut sum = 0.0;
        let mut tmp = [0f64; 16];
        for t in tmp.iter_mut().take(out.len()) {
            *t = self.gamma(alpha);
            sum += *t;
        }
        if sum <= 0.0 {
            let u = 1.0 / out.len() as f32;
            out.iter_mut().for_each(|o| *o = u);
            return;
        }
        for (o, t) in out.iter_mut().zip(tmp.iter()) {
            *o = (*t / sum) as f32;
        }
    }

    /// Sample an index proportionally to non-negative weights (returns None if all are zero).
    pub fn weighted(&mut self, weights: &[f32]) -> Option<usize> {
        let total: f64 = weights.iter().map(|&w| w.max(0.0) as f64).sum();
        if total <= 0.0 {
            return None;
        }
        let mut x = self.next_f64() * total;
        let mut last = None;
        for (i, &w) in weights.iter().enumerate() {
            let w = w.max(0.0) as f64;
            if w > 0.0 {
                last = Some(i);
                if x < w {
                    return Some(i);
                }
                x -= w;
            }
        }
        last
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirichlet_mean() {
        let mut r = Rng::new(1);
        let mut acc = [0f64; 7];
        let n = 20_000;
        let mut out = [0f32; 7];
        for _ in 0..n {
            r.dirichlet(1.0, &mut out);
            let s: f32 = out.iter().sum();
            assert!((s - 1.0).abs() < 1e-4);
            for i in 0..7 {
                acc[i] += out[i] as f64;
            }
        }
        for a in acc {
            assert!((a / n as f64 - 1.0 / 7.0).abs() < 0.01);
        }
    }

    #[test]
    fn below_range() {
        let mut r = Rng::new(3);
        let mut hist = [0u32; 7];
        for _ in 0..70_000 {
            hist[r.below(7) as usize] += 1;
        }
        for h in hist {
            assert!((h as i64 - 10_000).abs() < 600);
        }
    }
}
