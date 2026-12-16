//! Minimal overlay drawing for the snapshot endpoint: box outlines and the
//! counting line. No fonts, so no font dependency; colors carry the meaning.

use crate::config::{Axis, InspectionConfig};
use crate::frame::Detection;
use image::{Rgb, RgbImage};

const OK: Rgb<u8> = Rgb([40, 220, 90]);
const NOK: Rgb<u8> = Rgb([240, 50, 50]);
const UNSURE: Rgb<u8> = Rgb([250, 200, 30]);
const LINE: Rgb<u8> = Rgb([80, 170, 255]);

pub fn overlay(
    img: &mut RgbImage,
    dets: &[Detection],
    cfg: &InspectionConfig,
    min_conf: f32,
    unsure_high: f32,
) {
    let (w, h) = img.dimensions();
    match cfg.count_axis {
        Axis::X => {
            let x = ((cfg.line_position * w as f32) as u32).min(w.saturating_sub(1));
            rect(img, x, 0, x + 1, h.saturating_sub(1), LINE, 1);
        }
        Axis::Y => {
            let y = ((cfg.line_position * h as f32) as u32).min(h.saturating_sub(1));
            rect(img, 0, y, w.saturating_sub(1), y + 1, LINE, 1);
        }
    }
    for d in dets {
        let color = if d.confidence < min_conf {
            continue;
        } else if d.confidence < unsure_high {
            UNSURE
        } else if cfg.defect_classes.contains(&d.class) {
            NOK
        } else {
            OK
        };
        let x0 = (d.bbox.x0().clamp(0.0, 1.0) * w as f32) as u32;
        let y0 = (d.bbox.y0().clamp(0.0, 1.0) * h as f32) as u32;
        let x1 = (d.bbox.x1().clamp(0.0, 1.0) * w as f32) as u32;
        let y1 = (d.bbox.y1().clamp(0.0, 1.0) * h as f32) as u32;
        rect(img, x0, y0, x1, y1, color, 3);
    }
}

/// Rectangle outline with the given thickness, clipped to the image.
fn rect(img: &mut RgbImage, x0: u32, y0: u32, x1: u32, y1: u32, c: Rgb<u8>, t: u32) {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return;
    }
    let (x1, y1) = (x1.min(w - 1), y1.min(h - 1));
    for k in 0..t {
        for x in x0..=x1 {
            for y in [y0 + k, y1.saturating_sub(k)] {
                if y < h {
                    img.put_pixel(x, y, c);
                }
            }
        }
        for y in y0..=y1 {
            for x in [x0 + k, x1.saturating_sub(k)] {
                if x < w {
                    img.put_pixel(x, y, c);
                }
            }
        }
    }
}
