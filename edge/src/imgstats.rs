//! Cheap image statistics for drift monitoring. They run on every frame, so
//! they work on a sparse grid (about 160 x 120 samples) instead of every pixel.

use image::RgbImage;

#[derive(Clone, Copy, Debug, Default)]
pub struct ImageStats {
    /// Mean luma, 0..255.
    pub brightness: f32,
    /// Variance of a 4-neighbour Laplacian on the sample grid. Drops when the
    /// lens is dirty, fogged or out of focus.
    pub sharpness: f32,
}

fn luma(p: &image::Rgb<u8>) -> f32 {
    // BT.601 integer approximation.
    ((77 * p[0] as u32 + 150 * p[1] as u32 + 29 * p[2] as u32) >> 8) as f32
}

fn step_for(img: &RgbImage) -> u32 {
    (img.width() / 160).max(1)
}

pub fn brightness(img: &RgbImage) -> f32 {
    let step = step_for(img);
    let (mut sum, mut n) = (0.0f64, 0u32);
    for y in (0..img.height()).step_by(step as usize) {
        for x in (0..img.width()).step_by(step as usize) {
            sum += luma(img.get_pixel(x, y)) as f64;
            n += 1;
        }
    }
    if n == 0 {
        0.0
    } else {
        (sum / n as f64) as f32
    }
}

pub fn compute(img: &RgbImage) -> ImageStats {
    let step = step_for(img);
    let (w, h) = (img.width(), img.height());
    if w < 3 * step || h < 3 * step {
        return ImageStats::default();
    }
    let at = |x: u32, y: u32| luma(img.get_pixel(x, y));
    let (mut sum, mut lap_sum, mut lap_sq, mut n_px, mut n_lap) =
        (0.0f64, 0.0f64, 0.0f64, 0u32, 0u32);
    let mut y = step;
    while y + step < h {
        let mut x = step;
        while x + step < w {
            let c = at(x, y);
            sum += c as f64;
            n_px += 1;
            let lap =
                at(x - step, y) + at(x + step, y) + at(x, y - step) + at(x, y + step) - 4.0 * c;
            lap_sum += lap as f64;
            lap_sq += (lap * lap) as f64;
            n_lap += 1;
            x += step;
        }
        y += step;
    }
    let mean_lap = lap_sum / n_lap as f64;
    ImageStats {
        brightness: (sum / n_px as f64) as f32,
        sharpness: (lap_sq / n_lap as f64 - mean_lap * mean_lap).max(0.0) as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn flat_image_has_no_sharpness() {
        let img = RgbImage::from_pixel(320, 240, Rgb([100, 100, 100]));
        let s = compute(&img);
        assert!((s.brightness - 100.0).abs() < 1.0);
        assert!(s.sharpness < 1e-3);
    }

    #[test]
    fn edges_increase_sharpness() {
        let img = RgbImage::from_fn(320, 240, |x, _| {
            if (x / 4) % 2 == 0 {
                Rgb([0, 0, 0])
            } else {
                Rgb([255, 255, 255])
            }
        });
        assert!(compute(&img).sharpness > 1000.0);
    }
}
