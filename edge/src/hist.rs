//! Fixed-memory latency histogram with log-spaced buckets.
//!
//! Percentiles come from bucket upper bounds, so they are accurate to one
//! bucket width (about 12 %), which is plenty for "is p99 under 100 ms".
//! Two halves rotate every `half_life`, so the numbers describe roughly the
//! last one to two minutes instead of the whole uptime.

use serde::Serialize;
use std::time::{Duration, Instant};

/// 50 us * 1.12^127 is about 90 s, far above any request timeout.
const BUCKETS: usize = 128;
const MIN_US: f64 = 50.0;
const GROWTH: f64 = 1.12;

#[derive(Clone)]
struct Counts {
    buckets: [u32; BUCKETS],
    n: u64,
    sum_us: u64,
    max_us: u64,
}

impl Counts {
    fn new() -> Self {
        Self {
            buckets: [0; BUCKETS],
            n: 0,
            sum_us: 0,
            max_us: 0,
        }
    }
}

pub struct Histogram {
    cur: Counts,
    prev: Counts,
    rotated: Instant,
    half_life: Duration,
    lifetime_n: u64,
}

#[derive(Clone, Debug, Serialize, Default)]
pub struct LatencySummary {
    pub samples: u64,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
}

fn bucket_of(us: u64) -> usize {
    if (us as f64) <= MIN_US {
        return 0;
    }
    let b = ((us as f64 / MIN_US).ln() / GROWTH.ln()).ceil() as usize;
    b.min(BUCKETS - 1)
}

fn upper_bound_us(b: usize) -> f64 {
    MIN_US * GROWTH.powi(b as i32)
}

impl Histogram {
    pub fn new(half_life: Duration) -> Self {
        Self {
            cur: Counts::new(),
            prev: Counts::new(),
            rotated: Instant::now(),
            half_life,
            lifetime_n: 0,
        }
    }

    pub fn record(&mut self, d: Duration) {
        if self.rotated.elapsed() >= self.half_life {
            self.prev = std::mem::replace(&mut self.cur, Counts::new());
            self.rotated = Instant::now();
        }
        let us = d.as_micros().min(u64::MAX as u128) as u64;
        self.cur.buckets[bucket_of(us)] += 1;
        self.cur.n += 1;
        self.cur.sum_us += us;
        self.cur.max_us = self.cur.max_us.max(us);
        self.lifetime_n += 1;
    }

    pub fn summary(&self) -> LatencySummary {
        let n = self.cur.n + self.prev.n;
        if n == 0 {
            return LatencySummary {
                samples: self.lifetime_n,
                ..Default::default()
            };
        }
        let pct = |p: f64| -> f64 {
            let target = ((n as f64) * p).ceil().max(1.0) as u64;
            let mut acc = 0u64;
            for b in 0..BUCKETS {
                acc += (self.cur.buckets[b] + self.prev.buckets[b]) as u64;
                if acc >= target {
                    return upper_bound_us(b) / 1000.0;
                }
            }
            upper_bound_us(BUCKETS - 1) / 1000.0
        };
        LatencySummary {
            samples: self.lifetime_n,
            mean_ms: (self.cur.sum_us + self.prev.sum_us) as f64 / n as f64 / 1000.0,
            p50_ms: pct(0.50),
            p95_ms: pct(0.95),
            p99_ms: pct(0.99),
            max_ms: self.cur.max_us.max(self.prev.max_us) as f64 / 1000.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_are_within_one_bucket() {
        let mut h = Histogram::new(Duration::from_secs(3600));
        for ms in 1..=100u64 {
            h.record(Duration::from_millis(ms));
        }
        let s = h.summary();
        assert_eq!(s.samples, 100);
        assert!(
            (s.p50_ms - 50.0).abs() / 50.0 < GROWTH - 1.0 + 1e-9,
            "{}",
            s.p50_ms
        );
        assert!(
            (s.p99_ms - 99.0).abs() / 99.0 < GROWTH - 1.0 + 1e-9,
            "{}",
            s.p99_ms
        );
        assert!((s.mean_ms - 50.5).abs() < 0.01);
        assert_eq!(s.max_ms, 100.0);
    }

    #[test]
    fn huge_values_land_in_the_last_bucket() {
        let mut h = Histogram::new(Duration::from_secs(60));
        h.record(Duration::from_secs(3600 * 24));
        assert!(h.summary().p50_ms > 1000.0);
    }

    #[test]
    fn empty_is_zero() {
        let h = Histogram::new(Duration::from_secs(60));
        assert_eq!(h.summary().samples, 0);
    }
}
