//! USB webcam through nokhwa. The camera handle is not `Send` on every
//! platform, so it lives on its own thread and hands over frames through a
//! one-slot channel. A full slot means the pipeline is busy: the frame is
//! dropped instead of queued, which keeps latency flat.

use super::{Pacer, Source};
use crate::frame::{now_ms, Frame};
use anyhow::{anyhow, Result};
use image::RgbImage;
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{CameraIndex, RequestedFormat, RequestedFormatType};
use nokhwa::Camera;
use std::sync::mpsc::{sync_channel, Receiver, TrySendError};
use std::time::Instant;

pub struct Webcam {
    rx: Receiver<Result<(Instant, RgbImage), String>>,
    index: u32,
    seq: u64,
}

impl Webcam {
    pub fn open(index: u32, max_fps: f32) -> Result<Self> {
        let (tx, rx) = sync_channel(1);
        let (ready_tx, ready_rx) = sync_channel::<Result<(), String>>(1);
        std::thread::Builder::new()
            .name("webcam".into())
            .spawn(move || {
                let format = RequestedFormat::new::<RgbFormat>(
                    RequestedFormatType::AbsoluteHighestFrameRate,
                );
                let mut cam = match Camera::new(CameraIndex::Index(index), format)
                    .and_then(|mut c| c.open_stream().map(|_| c))
                {
                    Ok(c) => {
                        let _ = ready_tx.send(Ok(()));
                        c
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e.to_string()));
                        return;
                    }
                };
                let mut pacer = Pacer::new(max_fps);
                loop {
                    let item = cam
                        .frame()
                        .and_then(|buf| buf.decode_image::<RgbFormat>())
                        .map_err(|e| e.to_string())
                        .and_then(|img| {
                            let (w, h) = (img.width(), img.height());
                            RgbImage::from_raw(w, h, img.into_raw())
                                .ok_or_else(|| "bad frame buffer".to_string())
                        });
                    if item.is_ok() && !pacer.admit() {
                        continue;
                    }
                    match tx.try_send(item.map(|img| (Instant::now(), img))) {
                        Ok(()) | Err(TrySendError::Full(_)) => {}
                        Err(TrySendError::Disconnected(_)) => break,
                    }
                }
            })?;
        ready_rx
            .recv()
            .map_err(|_| anyhow!("webcam thread died"))?
            .map_err(|e| anyhow!("opening webcam {index}: {e}"))?;
        Ok(Self { rx, index, seq: 0 })
    }
}

impl Source for Webcam {
    fn next_frame(&mut self) -> Result<Option<Frame>> {
        let (captured, image) = match self.rx.recv() {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => return Err(anyhow!("webcam: {e}")),
            Err(_) => return Ok(None),
        };
        self.seq += 1;
        Ok(Some(Frame {
            seq: self.seq,
            captured,
            ts_ms: now_ms(),
            image,
            jpeg: None,
            truth: None,
        }))
    }

    fn describe(&self) -> String {
        format!("webcam {}", self.index)
    }
}
