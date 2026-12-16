//! Drift monitor.
//!
//! The first `baseline_frames` frames after start (or after a reset) define
//! "normal" for each signal: mean and standard deviation via Welford's
//! algorithm, so no samples are stored. After that the median of a fixed-size
//! window of recent values is compared against the baseline as a z-score.
//! The median (not the mean) makes a few odd frames, like a hand passing
//! through the image, irrelevant. An alert also needs `alert_after_frames`
//! consecutive frames over the threshold and clears with hysteresis.
//!
//! The signals are chosen to separate the usual causes on a line: brightness
//! (lighting), sharpness (focus, dirty lens), mean confidence and detections
//! per frame (the model itself, new part variants).

use crate::config::DriftConfig;
use serde::Serialize;
use std::collections::VecDeque;

pub const SIGNALS: [&str; 4] = [
    "brightness",
    "sharpness",
    "mean_confidence",
    "detections_per_frame",
];
const N: usize = SIGNALS.len();

/// Lower bounds for the baseline standard deviation. A static scene can have
/// almost zero variance, which would turn every tiny change into a huge
/// z-score. Absolute floor, then a floor relative to the baseline mean.
const SIGMA_FLOOR: [f64; N] = [3.0, 0.0, 0.04, 0.3];
const SIGMA_FLOOR_REL: [f64; N] = [0.0, 0.08, 0.0, 0.0];

#[derive(Default, Clone, Copy)]
struct Welford {
    n: u64,
    mean: f64,
    m2: f64,
}

impl Welford {
    fn push(&mut self, x: f64) {
        self.n += 1;
        let d = x - self.mean;
        self.mean += d / self.n as f64;
        self.m2 += d * (x - self.mean);
    }

    fn std(&self) -> f64 {
        if self.n < 2 {
            0.0
        } else {
            (self.m2 / (self.n - 1) as f64).sqrt()
        }
    }
}

#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum DriftState {
    Learning,
    Stable,
    Drift,
}

#[derive(Clone, Debug, Serialize)]
pub struct SignalReport {
    pub name: &'static str,
    pub baseline_mean: f64,
    pub baseline_std: f64,
    pub recent_median: Option<f64>,
    pub z: Option<f64>,
    pub over_threshold: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct DriftReport {
    pub state: DriftState,
    pub baseline_progress: f32,
    pub z_threshold: f32,
    pub signals: Vec<SignalReport>,
    /// Unix ms when the current alert started.
    pub alert_since_ms: Option<u64>,
    pub alerts_total: u64,
}

/// One frame's worth of signal values. `None` means "not measurable this
/// frame", e.g. mean confidence on a frame without detections.
pub type Sample = [Option<f64>; N];

pub struct DriftMonitor {
    cfg: DriftConfig,
    frames_seen: usize,
    base: [Welford; N],
    windows: [VecDeque<f64>; N],
    scratch: Vec<f64>,
    recent: [Option<f64>; N],
    z: [Option<f64>; N],
    over_streak: u32,
    under_streak: u32,
    state: DriftState,
    alert_since_ms: Option<u64>,
    alerts_total: u64,
}

impl DriftMonitor {
    pub fn new(cfg: DriftConfig) -> Self {
        let cap = cfg.window_frames;
        Self {
            frames_seen: 0,
            base: [Welford::default(); N],
            windows: std::array::from_fn(|_| VecDeque::with_capacity(cap)),
            scratch: Vec::with_capacity(cap),
            recent: [None; N],
            z: [None; N],
            over_streak: 0,
            under_streak: 0,
            state: DriftState::Learning,
            alert_since_ms: None,
            alerts_total: 0,
            cfg,
        }
    }

    /// Forget the baseline and learn a new one, e.g. after the customer
    /// confirmed that the new lighting is the new normal.
    pub fn reset(&mut self) {
        let alerts = self.alerts_total;
        *self = Self::new(self.cfg.clone());
        self.alerts_total = alerts;
    }

    pub fn state(&self) -> &DriftState {
        &self.state
    }

    /// Feeds one frame. Returns true when this frame raised a new alert.
    pub fn update(&mut self, sample: Sample, now_ms: u64) -> bool {
        self.frames_seen += 1;
        let learning = self.frames_seen <= self.cfg.baseline_frames;
        let cap = self.cfg.window_frames;
        for (i, value) in sample.into_iter().enumerate() {
            let Some(v) = value.filter(|v| v.is_finite()) else {
                continue;
            };
            if learning {
                self.base[i].push(v);
            } else {
                let w = &mut self.windows[i];
                if w.len() == cap {
                    w.pop_front();
                }
                w.push_back(v);
            }
        }
        if learning {
            return false;
        }
        if self.state == DriftState::Learning {
            self.state = DriftState::Stable;
        }

        let thr = self.cfg.z_threshold as f64;
        for i in 0..N {
            self.recent[i] = median(&self.windows[i], &mut self.scratch);
            self.z[i] = self.z_score(i);
        }
        let over = self.z.iter().flatten().any(|z| z.abs() > thr);
        let calm = self.z.iter().flatten().all(|z| z.abs() < 0.7 * thr);

        if over {
            self.over_streak += 1;
            self.under_streak = 0;
        } else if calm {
            self.under_streak += 1;
            self.over_streak = 0;
        }

        match self.state {
            DriftState::Stable if self.over_streak >= self.cfg.alert_after_frames => {
                self.state = DriftState::Drift;
                self.alert_since_ms = Some(now_ms);
                self.alerts_total += 1;
                true
            }
            DriftState::Drift if self.under_streak >= self.cfg.alert_after_frames => {
                self.state = DriftState::Stable;
                self.alert_since_ms = None;
                false
            }
            _ => false,
        }
    }

    fn z_score(&self, i: usize) -> Option<f64> {
        // Only judge once the window is reasonably full and the baseline exists.
        if self.windows[i].len() < self.cfg.window_frames / 2 || self.base[i].n < 5 {
            return None;
        }
        let b = &self.base[i];
        let sigma = b
            .std()
            .max(SIGMA_FLOOR[i])
            .max(SIGMA_FLOOR_REL[i] * b.mean.abs())
            .max(1e-9);
        Some((self.recent[i]? - b.mean) / sigma)
    }

    pub fn report(&self) -> DriftReport {
        let thr = self.cfg.z_threshold as f64;
        DriftReport {
            state: self.state.clone(),
            baseline_progress: (self.frames_seen as f32 / self.cfg.baseline_frames as f32).min(1.0),
            z_threshold: self.cfg.z_threshold,
            signals: (0..N)
                .map(|i| SignalReport {
                    name: SIGNALS[i],
                    baseline_mean: self.base[i].mean,
                    baseline_std: self.base[i].std(),
                    recent_median: self.recent[i],
                    z: self.z[i],
                    over_threshold: self.z[i].map(|z| z.abs() > thr).unwrap_or(false),
                })
                .collect(),
            alert_since_ms: self.alert_since_ms,
            alerts_total: self.alerts_total,
        }
    }
}

/// Median without allocating: copies into a reused scratch buffer and uses
/// quickselect.
fn median(w: &VecDeque<f64>, scratch: &mut Vec<f64>) -> Option<f64> {
    if w.is_empty() {
        return None;
    }
    scratch.clear();
    scratch.extend(w.iter().copied());
    let mid = scratch.len() / 2;
    let (_, m, _) = scratch.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    Some(*m)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> DriftConfig {
        DriftConfig {
            baseline_frames: 50,
            window_frames: 20,
            z_threshold: 3.0,
            alert_after_frames: 5,
        }
    }

    fn sample(brightness: f64, t: usize) -> Sample {
        // Small deterministic wobble so the baseline has some variance.
        let wobble = ((t % 7) as f64 - 3.0) * 0.5;
        [
            Some(brightness + wobble),
            Some(400.0 + wobble),
            Some(0.9),
            Some(2.0),
        ]
    }

    #[test]
    fn stable_scene_never_alerts() {
        let mut m = DriftMonitor::new(cfg());
        for t in 0..500 {
            assert!(!m.update(sample(110.0, t), 0));
        }
        assert_eq!(m.state(), &DriftState::Stable);
    }

    #[test]
    fn lighting_failure_alerts_and_recovers() {
        let mut m = DriftMonitor::new(cfg());
        for t in 0..100 {
            m.update(sample(110.0, t), 0);
        }
        let mut raised_at = None;
        for t in 100..200 {
            if m.update(sample(50.0, t), t as u64) {
                raised_at = Some(t);
            }
        }
        let raised_at = raised_at.expect("drift must be detected");
        // Half a window to flip the median plus the alert streak.
        assert!(raised_at < 100 + 20, "raised late at {raised_at}");
        let r = m.report();
        assert_eq!(r.state, DriftState::Drift);
        assert!(r.signals[0].over_threshold, "brightness is the cause");
        assert!(!r.signals[1].over_threshold, "sharpness is not");

        for t in 200..300 {
            m.update(sample(110.0, t), 0);
        }
        assert_eq!(m.state(), &DriftState::Stable);
        assert_eq!(m.report().alerts_total, 1);
    }

    #[test]
    fn short_glitch_is_ignored() {
        let mut m = DriftMonitor::new(cfg());
        for t in 0..100 {
            m.update(sample(110.0, t), 0);
        }
        // Someone walks past the camera: a few dark frames.
        for t in 100..106 {
            assert!(!m.update(sample(20.0, t), 0));
        }
        for t in 106..200 {
            assert!(!m.update(sample(110.0, t), 0));
        }
    }

    #[test]
    fn reset_relearns_but_keeps_alert_count() {
        let mut m = DriftMonitor::new(cfg());
        for t in 0..100 {
            m.update(sample(110.0, t), 0);
        }
        for t in 100..150 {
            m.update(sample(50.0, t), 0);
        }
        assert_eq!(m.state(), &DriftState::Drift);
        m.reset();
        assert_eq!(m.state(), &DriftState::Learning);
        for t in 0..200 {
            assert!(!m.update(sample(50.0, t), 0), "dark is the new normal");
        }
        assert_eq!(m.report().alerts_total, 1);
    }

    #[test]
    fn missing_values_are_skipped() {
        let mut m = DriftMonitor::new(cfg());
        for t in 0..200 {
            let mut s = sample(110.0, t);
            s[2] = None;
            m.update(s, 0);
        }
        assert!(m.report().signals[2].z.is_none());
    }
}
