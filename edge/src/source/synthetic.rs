//! A generated conveyor belt with parts moving left to right. Some parts carry
//! a dark defect mark. Optionally the light "fails" after a while, which is the
//! classic cause of model drift on a real line.

use super::{Pacer, Source};
use crate::frame::{now_ms, BBox, Class, Detection, Frame};
use crate::rng::XorShift;
use anyhow::Result;
use image::{Rgb, RgbImage};
use std::time::Instant;

const W: u32 = 640;
const H: u32 = 480;
const BELT_TOP: u32 = 90;
const BELT_BOTTOM: u32 = 390;
const PART_W: u32 = 70;
const PART_H: u32 = 90;

struct Part {
    x: f32,
    y: f32,
    defect: bool,
}

pub struct Synthetic {
    pacer: Pacer,
    fps: f32,
    defect_rate: f32,
    drop_after_s: Option<f32>,
    rng: XorShift,
    parts: Vec<Part>,
    seq: u64,
    started: Instant,
    belt_offset: f32,
    next_spawn_in: f32,
    part_ok: Class,
    part_defect: Class,
}

impl Synthetic {
    pub fn new(fps: f32, defect_rate: f32, drop_after_s: Option<f32>, seed: u64) -> Self {
        Self {
            pacer: Pacer::new(fps),
            fps: fps.max(0.1),
            defect_rate: defect_rate.clamp(0.0, 1.0),
            drop_after_s,
            rng: XorShift::new(seed),
            parts: Vec::with_capacity(8),
            seq: 0,
            started: Instant::now(),
            belt_offset: 0.0,
            next_spawn_in: 0.0,
            part_ok: "part_ok".into(),
            part_defect: "part_defect".into(),
        }
    }

    /// Advances the scene by one frame and renders it. Public so benchmarks
    /// and tests can generate frames without the pacing sleep.
    pub fn step(&mut self) -> Frame {
        let dt = 1.0 / self.fps;
        let speed = W as f32 * 0.22; // pixels per second
        self.belt_offset = (self.belt_offset + speed * dt) % 40.0;
        for p in &mut self.parts {
            p.x += speed * dt;
        }
        self.parts.retain(|p| p.x - (PART_W as f32) < W as f32);

        self.next_spawn_in -= dt;
        if self.next_spawn_in <= 0.0 {
            let span = (BELT_BOTTOM - BELT_TOP - PART_H - 20) as f32;
            self.parts.push(Part {
                x: -(PART_W as f32) / 2.0,
                y: BELT_TOP as f32 + 10.0 + PART_H as f32 / 2.0 + self.rng.next_f32() * span,
                defect: self.rng.next_f32() < self.defect_rate,
            });
            self.next_spawn_in = 0.9 + self.rng.next_f32() * 0.8;
        }

        let light = match self.drop_after_s {
            Some(t) if self.started.elapsed().as_secs_f32() > t => 0.45,
            _ => 1.0,
        };

        let mut img = RgbImage::new(W, H);
        self.render(&mut img, light);

        let truth = self
            .parts
            .iter()
            .map(|p| Detection {
                class: if p.defect {
                    self.part_defect.clone()
                } else {
                    self.part_ok.clone()
                },
                confidence: 1.0,
                bbox: clip(BBox {
                    cx: p.x / W as f32,
                    cy: p.y / H as f32,
                    w: PART_W as f32 / W as f32,
                    h: PART_H as f32 / H as f32,
                }),
            })
            .filter(|d| d.bbox.w > 0.02)
            .collect();

        self.seq += 1;
        Frame {
            seq: self.seq,
            captured: Instant::now(),
            ts_ms: now_ms(),
            image: img,
            jpeg: None,
            truth: Some(truth),
        }
    }

    fn render(&self, img: &mut RgbImage, light: f32) {
        let shade = |v: f32| -> u8 { (v * light).clamp(0.0, 255.0) as u8 };
        let off = self.belt_offset as u32;
        for (x, y, px) in img.enumerate_pixels_mut() {
            let v = if !(BELT_TOP..BELT_BOTTOM).contains(&y) {
                55.0
            } else if (x + 40 - off) % 40 < 3 {
                85.0
            } else {
                110.0
            };
            *px = Rgb([shade(v), shade(v), shade(v + 4.0)]);
        }
        for p in &self.parts {
            let x0 = p.x - PART_W as f32 / 2.0;
            let y0 = p.y - PART_H as f32 / 2.0;
            fill(
                img,
                x0,
                y0,
                PART_W,
                PART_H,
                [shade(205.0), shade(172.0), shade(92.0)],
            );
            // A machined hole in the middle of every part.
            fill(
                img,
                p.x - 9.0,
                p.y - 9.0,
                18,
                18,
                [shade(70.0), shade(62.0), shade(50.0)],
            );
            if p.defect {
                fill(
                    img,
                    x0 + 8.0,
                    y0 + 10.0,
                    22,
                    14,
                    [shade(95.0), shade(28.0), shade(24.0)],
                );
            }
        }
    }
}

impl Source for Synthetic {
    fn next_frame(&mut self) -> Result<Option<Frame>> {
        self.pacer.wait();
        Ok(Some(self.step()))
    }

    fn describe(&self) -> String {
        format!("synthetic conveyor @ {} fps", self.fps)
    }
}

fn fill(img: &mut RgbImage, x0: f32, y0: f32, w: u32, h: u32, c: [u8; 3]) {
    let (iw, ih) = img.dimensions();
    let xs = x0.max(0.0) as u32;
    let ys = y0.max(0.0) as u32;
    let xe = ((x0 + w as f32).max(0.0) as u32).min(iw);
    let ye = ((y0 + h as f32).max(0.0) as u32).min(ih);
    for y in ys..ye {
        for x in xs..xe {
            img.put_pixel(x, y, Rgb(c));
        }
    }
}

fn clip(b: BBox) -> BBox {
    let x0 = b.x0().clamp(0.0, 1.0);
    let x1 = b.x1().clamp(0.0, 1.0);
    let y0 = b.y0().clamp(0.0, 1.0);
    let y1 = b.y1().clamp(0.0, 1.0);
    BBox {
        cx: (x0 + x1) / 2.0,
        cy: (y0 + y1) / 2.0,
        w: x1 - x0,
        h: y1 - y0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_move_right_and_carry_truth() {
        let mut s = Synthetic::new(15.0, 0.5, None, 3);
        let mut seen = 0;
        let mut last_x: Option<f32> = None;
        for _ in 0..60 {
            let f = s.step();
            let t = f.truth.unwrap();
            let x = t
                .first()
                .map(|d| d.bbox.cx)
                .filter(|x| (0.2..0.8).contains(x));
            if let (Some(prev), Some(x)) = (last_x, x) {
                assert!(x > prev, "parts only move right");
                seen += 1;
            }
            last_x = x;
        }
        assert!(seen > 20, "{seen}");
    }
}
