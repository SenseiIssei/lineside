//! Frame sources. Each source paces itself and blocks in `next_frame` until a
//! frame is due, so the capture thread never spins.

mod folder;
mod mjpeg;
mod synthetic;
#[cfg(feature = "webcam")]
mod webcam;

pub use mjpeg::JpegScanner;
pub use synthetic::Synthetic;

use crate::config::SourceConfig;
use crate::frame::Frame;
use anyhow::Result;
use std::time::{Duration, Instant};

pub trait Source: Send {
    /// Blocks until the next frame. `Ok(None)` means the source is exhausted.
    fn next_frame(&mut self) -> Result<Option<Frame>>;
    fn describe(&self) -> String;
}

pub fn build(cfg: &SourceConfig) -> Result<Box<dyn Source>> {
    Ok(match cfg {
        SourceConfig::Synthetic {
            fps,
            defect_rate,
            lighting_drop_after_s,
            seed,
        } => Box::new(Synthetic::new(
            *fps,
            *defect_rate,
            *lighting_drop_after_s,
            *seed,
        )),
        SourceConfig::Mjpeg { url, max_fps } => Box::new(mjpeg::Mjpeg::new(url.clone(), *max_fps)),
        SourceConfig::Folder { path, fps, looped } => {
            Box::new(folder::Folder::open(path, *fps, *looped)?)
        }
        #[cfg(feature = "webcam")]
        SourceConfig::Webcam { index, max_fps } => {
            Box::new(webcam::Webcam::open(*index, *max_fps)?)
        }
        #[cfg(not(feature = "webcam"))]
        SourceConfig::Webcam { .. } => {
            anyhow::bail!("this build has no webcam support, rebuild with `--features webcam`")
        }
    })
}

/// Sleeps until the next frame slot for a target rate. Keeps a fixed cadence
/// instead of sleeping a fixed time after each frame, so slow frames do not
/// make the stream drift.
pub(crate) struct Pacer {
    period: Duration,
    next: Instant,
}

impl Pacer {
    pub fn new(fps: f32) -> Self {
        let fps = fps.clamp(0.1, 240.0);
        Self {
            period: Duration::from_secs_f32(1.0 / fps),
            next: Instant::now(),
        }
    }

    pub fn wait(&mut self) {
        let now = Instant::now();
        if self.next > now {
            std::thread::sleep(self.next - now);
            self.next += self.period;
        } else {
            // Behind schedule: do not try to catch up with a burst.
            self.next = now + self.period;
        }
    }

    /// For sources that produce frames on their own clock (cameras): returns
    /// false if this frame should be skipped to respect `max_fps`.
    pub fn admit(&mut self) -> bool {
        let now = Instant::now();
        if now >= self.next {
            self.next = now + self.period;
            true
        } else {
            false
        }
    }
}
