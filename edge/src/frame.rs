//! Core data types that flow through the pipeline.

use image::RgbImage;
use serde::Serialize;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// One captured camera frame.
pub struct Frame {
    pub seq: u64,
    /// Monotonic capture time, used for latency measurement.
    pub captured: Instant,
    /// Wall clock capture time in Unix milliseconds, used in events.
    pub ts_ms: u64,
    pub image: RgbImage,
    /// The camera's own JPEG bytes for `image`, if it delivered one. Forwarded
    /// to the model unchanged when no resize is needed, which saves an encode.
    pub jpeg: Option<Vec<u8>>,
    /// Ground truth, only set by the synthetic source. Lets the mock detector
    /// and the end-to-end tests run without a model or a camera.
    pub truth: Option<Vec<Detection>>,
}

/// Axis-aligned box in normalized image coordinates (0..1), center based like
/// the Roboflow response format.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct BBox {
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
}

impl BBox {
    pub fn x0(&self) -> f32 {
        self.cx - self.w / 2.0
    }
    pub fn y0(&self) -> f32 {
        self.cy - self.h / 2.0
    }
    pub fn x1(&self) -> f32 {
        self.cx + self.w / 2.0
    }
    pub fn y1(&self) -> f32 {
        self.cy + self.h / 2.0
    }

    pub fn area(&self) -> f32 {
        self.w.max(0.0) * self.h.max(0.0)
    }

    /// Intersection over union. 0 for disjoint boxes, 1 for identical ones.
    pub fn iou(&self, other: &BBox) -> f32 {
        let ix = (self.x1().min(other.x1()) - self.x0().max(other.x0())).max(0.0);
        let iy = (self.y1().min(other.y1()) - self.y0().max(other.y0())).max(0.0);
        let inter = ix * iy;
        let union = self.area() + other.area() - inter;
        if union <= f32::EPSILON {
            0.0
        } else {
            inter / union
        }
    }
}

/// A class name. Shared, so passing detections around never copies strings.
pub type Class = Arc<str>;

/// Hands out one shared `Class` per distinct name. A model has a handful of
/// classes, so a linear scan beats hashing and the table never grows past them.
#[derive(Default)]
pub struct Classes(Vec<Class>);

impl Classes {
    pub fn get(&mut self, name: &str) -> Class {
        if let Some(c) = self.0.iter().find(|c| &***c == name) {
            return c.clone();
        }
        let c: Class = name.into();
        self.0.push(c.clone());
        c
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Detection {
    pub class: Class,
    pub confidence: f32,
    pub bbox: BBox,
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b(cx: f32, cy: f32, w: f32, h: f32) -> BBox {
        BBox { cx, cy, w, h }
    }

    #[test]
    fn classes_are_shared_not_copied() {
        let mut c = Classes::default();
        let a = c.get("part_ok");
        let b = c.get("part_ok");
        assert!(Arc::ptr_eq(&a, &b));
        assert!(!Arc::ptr_eq(&a, &c.get("part_defect")));
    }

    #[test]
    fn iou_identical_is_one() {
        let a = b(0.5, 0.5, 0.2, 0.2);
        assert!((a.iou(&a) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn iou_disjoint_is_zero() {
        assert_eq!(b(0.1, 0.1, 0.1, 0.1).iou(&b(0.9, 0.9, 0.1, 0.1)), 0.0);
    }

    #[test]
    fn iou_half_overlap() {
        // Two 0.2 x 0.2 boxes shifted by half a width: inter = 0.02, union = 0.06.
        let v = b(0.5, 0.5, 0.2, 0.2).iou(&b(0.6, 0.5, 0.2, 0.2));
        assert!((v - 1.0 / 3.0).abs() < 1e-5, "{v}");
    }
}
