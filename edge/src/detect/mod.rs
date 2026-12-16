//! Object detectors. The pipeline only knows this trait, so the model runtime
//! can change (local Inference server, cloud, in-process ONNX later) without
//! touching tracking, drift or active learning.

mod mock;
mod roboflow;

pub use mock::Mock;
pub use roboflow::{parse_response, Roboflow};

use crate::config::DetectorConfig;
use crate::frame::Detection;
use anyhow::Result;
use image::RgbImage;

pub struct DetectInput<'a> {
    /// The resized frame, already JPEG encoded for transport.
    pub jpeg: &'a [u8],
    pub image: &'a RgbImage,
    /// Synthetic ground truth, if the source has it.
    pub truth: Option<&'a [Detection]>,
}

pub trait Detector: Send {
    fn detect(&mut self, input: &DetectInput) -> Result<Vec<Detection>>;
    fn describe(&self) -> String;
}

pub fn build(cfg: &DetectorConfig) -> Result<Box<dyn Detector>> {
    Ok(match cfg {
        DetectorConfig::Mock { latency_ms } => Box::new(Mock::new(*latency_ms, 11)),
        DetectorConfig::Roboflow {
            api_url,
            model_id,
            confidence,
            timeout_ms,
        } => Box::new(Roboflow::new(api_url, model_id, *confidence, *timeout_ms)?),
    })
}
