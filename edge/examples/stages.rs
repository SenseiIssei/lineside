//! Per-stage timing of the image path: the first version against the current one.
//!
//!     cargo run --release --example stages
//!
//! The input is a noisy, textured scene encoded as JPEG, like a camera frame
//! from an MJPEG stream. Medians over 200 runs on one core.

use image::codecs::jpeg::JpegEncoder;
use image::{Rgb, RgbImage};
use lineside_edge::{codec, imgstats};
use std::time::{Duration, Instant};

const RUNS: usize = 200;
const MAX_SIDE: u32 = 640;
const QUALITY: u8 = 80;

fn scene(w: u32, h: u32) -> RgbImage {
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    RgbImage::from_fn(w, h, |x, y| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let noise = (s >> 59) as i32 - 16;
        let stripe = if (x / 23) % 2 == 0 { 30 } else { 0 };
        let part = if (x / 160 + y / 160) % 3 == 0 { 70 } else { 0 };
        let v = |base: i32| (base + noise + stripe + part).clamp(0, 255) as u8;
        Rgb([
            v(90 + (y * 60 / h) as i32),
            v(95),
            v(100 + (x * 40 / w) as i32),
        ])
    })
}

fn median(mut f: impl FnMut()) -> Duration {
    for _ in 0..10 {
        f();
    }
    let mut t: Vec<Duration> = (0..RUNS)
        .map(|_| {
            let s = Instant::now();
            f();
            s.elapsed()
        })
        .collect();
    t.sort();
    t[RUNS / 2]
}

fn ms(d: Duration) -> String {
    format!("{:.2} ms", d.as_secs_f64() * 1000.0)
}

fn row(name: &str, before: Duration, now: Duration, note: &str) {
    println!("  {name:<18}{:>10}{:>10}  {note}", ms(before), ms(now));
}

fn main() {
    for (w, h) in [(640u32, 480u32), (1280, 720), (1920, 1080)] {
        let mut jpeg = Vec::new();
        JpegEncoder::new_with_quality(&mut jpeg, 85)
            .encode_image(&scene(w, h))
            .unwrap();
        println!("\n{w}x{h} camera frame ({} KB JPEG)", jpeg.len() / 1024);
        println!("  {:<18}{:>10}{:>10}", "stage", "before", "now");

        // Decode. Before: `to_rgb8` copied the pixels once more.
        let dec_before = median(|| {
            std::hint::black_box(image::load_from_memory(&jpeg).unwrap().to_rgb8());
        });
        let dec_now = median(|| {
            std::hint::black_box(codec::decode(&jpeg).unwrap());
        });
        row("decode", dec_before, dec_now, "");

        // Resize to model size. Before: image::imageops::thumbnail.
        let full = codec::decode(&jpeg).unwrap();
        let (nw, nh) = codec::fitted_size(w, h, MAX_SIDE);
        let resized = (nw, nh) != (w, h);
        let mut fitter = codec::Fitter::new();
        let (rs_before, rs_now) = if resized {
            (
                median(|| {
                    std::hint::black_box(image::imageops::thumbnail(&full, nw, nh));
                }),
                median(|| {
                    std::hint::black_box(fitter.fit(full.clone(), MAX_SIDE).unwrap());
                }),
            )
        } else {
            (Duration::ZERO, Duration::ZERO)
        };
        row(
            "resize",
            rs_before,
            rs_now,
            if resized { "" } else { "already model size" },
        );

        // Encode for the model. Now skipped when the camera JPEG fits as is.
        let small = fitter.fit(full.clone(), MAX_SIDE).unwrap();
        let mut buf = Vec::new();
        let enc_before = median(|| {
            buf.clear();
            JpegEncoder::new_with_quality(&mut buf, QUALITY)
                .encode_image(&small)
                .unwrap();
        });
        let enc_now = if resized {
            median(|| codec::encode(&small, QUALITY, &mut buf).unwrap())
        } else {
            Duration::ZERO
        };
        row(
            "encode",
            enc_before,
            enc_now,
            if resized {
                ""
            } else {
                "camera bytes forwarded"
            },
        );

        let stats = median(|| {
            std::hint::black_box(imgstats::compute(&small));
        });
        row("drift stats", stats, stats, "");
        row(
            "total",
            dec_before + rs_before + enc_before + stats,
            dec_now + rs_now + enc_now + stats,
            "",
        );
    }
}
