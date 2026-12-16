//! JPEG in and out plus resizing, the most expensive per-frame work besides
//! the model itself. Measured with `cargo run --release --example stages`.
//!
//! - Decode: `image`'s zune-jpeg backend, taken without an extra RGB copy.
//! - Resize: `fast_image_resize` (SIMD convolution) with reused scratch
//!   buffers. `image::imageops::thumbnail` needed 9 ms for 1080p -> 640.
//! - Encode: `jpeg-encoder` (AVX2 when available), 3 to 5 times faster than
//!   `image`'s encoder here.
//! - Skip work: a camera JPEG that is already small enough goes to the model
//!   byte for byte, no re-encode.

use anyhow::{anyhow, Result};
use fast_image_resize::images::{TypedImage, TypedImageRef};
use fast_image_resize::pixels::U8x3;
use fast_image_resize::{FilterType, ResizeAlg, ResizeOptions, Resizer};
use image::RgbImage;

pub fn decode(jpeg: &[u8]) -> Result<RgbImage> {
    // `into_rgb8` moves the buffer when the JPEG is RGB already (the usual
    // case); `to_rgb8` would always copy it.
    Ok(image::load_from_memory_with_format(jpeg, image::ImageFormat::Jpeg)?.into_rgb8())
}

/// Encodes into `out`, which is cleared first and reused between frames.
pub fn encode(img: &RgbImage, quality: u8, out: &mut Vec<u8>) -> Result<()> {
    out.clear();
    let (w, h) = img.dimensions();
    let w = u16::try_from(w).map_err(|_| anyhow!("image too wide for JPEG"))?;
    let h = u16::try_from(h).map_err(|_| anyhow!("image too high for JPEG"))?;
    jpeg_encoder::Encoder::new(&mut *out, quality.clamp(1, 100)).encode(
        img.as_raw(),
        w,
        h,
        jpeg_encoder::ColorType::Rgb,
    )?;
    Ok(())
}

/// Target size with the longest side at most `max_side`, aspect kept.
pub fn fitted_size(w: u32, h: u32, max_side: u32) -> (u32, u32) {
    let long = w.max(h);
    if long <= max_side {
        return (w, h);
    }
    let scale = max_side as f64 / long as f64;
    (
        ((w as f64 * scale).round() as u32).max(1),
        ((h as f64 * scale).round() as u32).max(1),
    )
}

/// Downscaler that keeps its scratch buffers between frames.
pub struct Fitter {
    resizer: Resizer,
    options: ResizeOptions,
}

impl Default for Fitter {
    fn default() -> Self {
        Self::new()
    }
}

impl Fitter {
    pub fn new() -> Self {
        Self {
            resizer: Resizer::new(),
            // Bilinear with a kernel that widens with the scale factor: no
            // aliasing on fine textures, and cheaper than Lanczos for a model
            // input that gets normalized anyway.
            options: ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear)),
        }
    }

    /// Downscales so the longest side is at most `max_side`. Takes ownership
    /// so an image that is already small enough passes through untouched.
    pub fn fit(&mut self, img: RgbImage, max_side: u32) -> Result<RgbImage> {
        let (w, h) = img.dimensions();
        let (nw, nh) = fitted_size(w, h, max_side);
        if (nw, nh) == (w, h) {
            return Ok(img);
        }
        let src = TypedImageRef::<U8x3>::from_buffer(w, h, img.as_raw())
            .map_err(|e| anyhow!("resize source: {e:?}"))?;
        let mut out = vec![0u8; nw as usize * nh as usize * 3];
        {
            let mut dst = TypedImage::<U8x3>::from_buffer(nw, nh, &mut out)
                .map_err(|e| anyhow!("resize target: {e:?}"))?;
            self.resizer
                .resize_typed(&src, &mut dst, &self.options)
                .map_err(|e| anyhow!("resize: {e:?}"))?;
        }
        RgbImage::from_raw(nw, nh, out).ok_or_else(|| anyhow!("resize size mismatch"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    fn pattern(w: u32, h: u32) -> RgbImage {
        RgbImage::from_fn(w, h, |x, y| Rgb([(x % 256) as u8, (y % 256) as u8, 128]))
    }

    #[test]
    fn encode_then_decode_roundtrips() {
        let mut bytes = Vec::new();
        encode(&pattern(320, 240), 85, &mut bytes).unwrap();
        assert_eq!(&bytes[..2], &[0xFF, 0xD8]);
        let back = decode(&bytes).unwrap();
        assert_eq!(back.dimensions(), (320, 240));
        // Lossy, but close: compare one pixel loosely.
        let p = back.get_pixel(100, 50);
        assert!(
            (p[0] as i32 - 100).abs() < 12 && (p[1] as i32 - 50).abs() < 12,
            "{p:?}"
        );
    }

    #[test]
    fn encode_reuses_and_clears_the_buffer() {
        let mut bytes = vec![1, 2, 3];
        encode(&pattern(64, 64), 80, &mut bytes).unwrap();
        assert_eq!(&bytes[..2], &[0xFF, 0xD8]);
    }

    #[test]
    fn fit_keeps_aspect_and_skips_small_images() {
        let mut f = Fitter::new();
        assert_eq!(
            f.fit(pattern(1920, 1080), 640).unwrap().dimensions(),
            (640, 360)
        );
        assert_eq!(
            f.fit(pattern(480, 640), 640).unwrap().dimensions(),
            (480, 640)
        );
        assert_eq!(
            f.fit(pattern(320, 240), 640).unwrap().dimensions(),
            (320, 240)
        );
    }

    #[test]
    fn fit_preserves_content() {
        // A flat color must stay that color after resizing.
        let img = RgbImage::from_pixel(1280, 720, Rgb([10, 200, 90]));
        let small = Fitter::new().fit(img, 640).unwrap();
        assert!(small.pixels().all(|p| p.0 == [10, 200, 90]));
    }

    #[test]
    fn garbage_is_an_error() {
        assert!(decode(b"not a jpeg").is_err());
    }
}
