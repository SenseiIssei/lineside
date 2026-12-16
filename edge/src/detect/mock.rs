//! Stand-in for a trained model when running the synthetic conveyor.
//!
//! It returns the ground truth, but behaves like a real model would: boxes
//! jitter, confidence depends on how well lit the scene is, and in poor light
//! defects are sometimes missed. That is what makes the drift and active
//! learning paths observable in the demo.

use super::{DetectInput, Detector};
use crate::frame::{BBox, Class, Detection};
use crate::imgstats;
use crate::rng::XorShift;
use anyhow::Result;
use std::time::Duration;

pub struct Mock {
    latency: Duration,
    rng: XorShift,
    part_ok: Class,
}

impl Mock {
    pub fn new(latency_ms: u64, seed: u64) -> Self {
        Self {
            latency: Duration::from_millis(latency_ms),
            rng: XorShift::new(seed),
            part_ok: "part_ok".into(),
        }
    }
}

impl Detector for Mock {
    fn detect(&mut self, input: &DetectInput) -> Result<Vec<Detection>> {
        if !self.latency.is_zero() {
            std::thread::sleep(self.latency);
        }
        let Some(truth) = input.truth else {
            return Ok(Vec::new());
        };
        // Brightness 0..255. Around 110 on a well lit belt, ~50 after the light fails.
        let light = (imgstats::brightness(input.image) / 110.0).clamp(0.0, 1.0);
        let mut out = Vec::with_capacity(truth.len());
        for t in truth {
            let noise = self.rng.next_f32() - 0.5;
            let mut conf = (0.55 + 0.4 * light + 0.12 * noise).clamp(0.05, 0.99);
            let mut class = t.class.clone();
            if light < 0.6 && &*class == "part_defect" && self.rng.next_f32() < 0.5 {
                // The defect mark disappears in the dark: the model sees a good part.
                class = self.part_ok.clone();
                conf *= 0.8;
            }
            let j = |r: &mut XorShift| (r.next_f32() - 0.5) * 0.01;
            out.push(Detection {
                class,
                confidence: conf,
                bbox: BBox {
                    cx: t.bbox.cx + j(&mut self.rng),
                    cy: t.bbox.cy + j(&mut self.rng),
                    w: t.bbox.w,
                    h: t.bbox.h,
                },
            });
        }
        Ok(out)
    }

    fn describe(&self) -> String {
        "mock model (synthetic ground truth)".into()
    }
}
