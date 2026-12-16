//! Node configuration, loaded from a TOML file.
//!
//! Secrets are never part of the file: the Roboflow API key comes from the
//! `ROBOFLOW_API_KEY` environment variable, so configs can be committed and
//! copied between devices safely.

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default = "d_camera_id")]
    pub camera_id: String,
    #[serde(default = "d_data_dir")]
    pub data_dir: PathBuf,
    pub source: SourceConfig,
    pub detector: DetectorConfig,
    #[serde(default)]
    pub inspection: InspectionConfig,
    #[serde(default)]
    pub drift: DriftConfig,
    #[serde(default)]
    pub active_learning: ActiveLearningConfig,
    #[serde(default)]
    pub api: ApiConfig,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SourceConfig {
    /// Generated conveyor scene. Needs no camera, used for demos and tests.
    Synthetic {
        #[serde(default = "d_fps")]
        fps: f32,
        #[serde(default = "d_defect_rate")]
        defect_rate: f32,
        /// Simulates a lighting failure after this many seconds.
        #[serde(default)]
        lighting_drop_after_s: Option<f32>,
        #[serde(default = "d_seed")]
        seed: u64,
    },
    /// MJPEG over HTTP: IP cameras and phone camera apps.
    Mjpeg {
        url: String,
        #[serde(default = "d_fps")]
        max_fps: f32,
    },
    /// Replays a folder of JPEG/PNG images in name order.
    Folder {
        path: PathBuf,
        #[serde(default = "d_fps")]
        fps: f32,
        #[serde(default = "d_true")]
        looped: bool,
    },
    /// Local USB webcam (needs the `webcam` cargo feature).
    Webcam {
        #[serde(default)]
        index: u32,
        #[serde(default = "d_fps")]
        max_fps: f32,
    },
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DetectorConfig {
    /// Returns the synthetic ground truth with realistic noise.
    Mock {
        #[serde(default = "d_mock_latency")]
        latency_ms: u64,
    },
    /// Any Roboflow object detection model, served by a local Inference
    /// server (`http://localhost:9001`) or the Serverless API.
    Roboflow {
        #[serde(default = "d_api_url")]
        api_url: String,
        /// `project/version`, e.g. `lineside-parts/3`.
        model_id: String,
        /// Threshold sent to the server. Keep it below
        /// `inspection.min_confidence` so uncertain detections still reach
        /// the active learning sampler.
        #[serde(default = "d_server_conf")]
        confidence: f32,
        #[serde(default = "d_timeout")]
        timeout_ms: u64,
    },
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct InspectionConfig {
    /// Class names that mean "reject this part".
    pub defect_classes: Vec<String>,
    /// Detections below this are ignored by the tracker. Adjustable at runtime.
    pub min_confidence: f32,
    /// Longest side of the image sent to the model, in pixels.
    pub max_side: u32,
    pub jpeg_quality: u8,
    /// Parts are counted when their center crosses this line.
    pub count_axis: Axis,
    pub line_position: f32,
    pub iou_match: f32,
    /// Frames a track may go unseen before it is dropped.
    pub max_age_frames: u64,
    /// Frames a track needs before it may be counted.
    pub min_hits: u32,
    /// Share of the confidence weighted votes that must say "defect" for a NOK
    /// verdict. Below 0.5 on purpose: a missed defect costs more than a
    /// re-check.
    pub defect_vote_share: f32,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Axis {
    X,
    Y,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct DriftConfig {
    pub baseline_frames: usize,
    pub window_frames: usize,
    pub z_threshold: f32,
    /// Consecutive frames over the threshold before an alert is raised.
    pub alert_after_frames: u32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ActiveLearningConfig {
    pub enabled: bool,
    /// Roboflow project slug that receives the images. Without it, images are
    /// still spooled locally and can be uploaded later.
    pub project: Option<String>,
    pub upload_api: String,
    pub batch: String,
    pub uncertain_low: f32,
    pub uncertain_high: f32,
    pub max_per_minute: u32,
    /// During a drift alert, keep one frame every N seconds.
    pub drift_sample_every_s: f32,
    /// Bootstrap mode for day one on site: keep one frame every N seconds no
    /// matter what, to build the first dataset.
    pub bootstrap_every_s: Option<f32>,
    pub spool_max_files: usize,
    pub spool_max_mb: u64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ApiConfig {
    /// Use 0.0.0.0 only on a trusted network, e.g. to open the dashboard on a
    /// phone. The API has no authentication.
    pub bind: String,
}

impl InspectionConfig {
    pub fn is_defect(&self, class: &str) -> bool {
        self.defect_classes.iter().any(|c| c == class)
    }
}

impl Default for InspectionConfig {
    fn default() -> Self {
        Self {
            defect_classes: vec!["part_defect".into()],
            min_confidence: 0.4,
            max_side: 640,
            jpeg_quality: 80,
            count_axis: Axis::X,
            line_position: 0.5,
            iou_match: 0.2,
            max_age_frames: 8,
            min_hits: 2,
            defect_vote_share: 0.4,
        }
    }
}

impl Default for DriftConfig {
    fn default() -> Self {
        Self {
            baseline_frames: 150,
            window_frames: 45,
            z_threshold: 3.0,
            alert_after_frames: 20,
        }
    }
}

impl Default for ActiveLearningConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            project: None,
            upload_api: "https://api.roboflow.com".into(),
            batch: "lineside-active-learning".into(),
            uncertain_low: 0.25,
            uncertain_high: 0.6,
            max_per_minute: 6,
            drift_sample_every_s: 10.0,
            bootstrap_every_s: None,
            spool_max_files: 500,
            spool_max_mb: 200,
        }
    }
}

impl Default for ApiConfig {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:7480".into(),
        }
    }
}

fn d_camera_id() -> String {
    "line-1".into()
}
fn d_data_dir() -> PathBuf {
    PathBuf::from("lineside-data")
}
fn d_fps() -> f32 {
    10.0
}
fn d_defect_rate() -> f32 {
    0.15
}
fn d_seed() -> u64 {
    7
}
fn d_true() -> bool {
    true
}
fn d_mock_latency() -> u64 {
    25
}
fn d_api_url() -> String {
    "http://localhost:9001".into()
}
fn d_server_conf() -> f32 {
    0.2
}
fn d_timeout() -> u64 {
    3000
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading config {}", path.display()))?;
        let cfg: Config =
            toml::from_str(&text).with_context(|| format!("parsing config {}", path.display()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Self-contained demo: synthetic conveyor, mock model, lighting failure
    /// after 40 seconds so drift detection and active learning can be seen.
    pub fn demo() -> Self {
        Self {
            camera_id: "demo-line".into(),
            data_dir: d_data_dir(),
            source: SourceConfig::Synthetic {
                fps: 15.0,
                defect_rate: d_defect_rate(),
                lighting_drop_after_s: Some(40.0),
                seed: d_seed(),
            },
            detector: DetectorConfig::Mock {
                latency_ms: d_mock_latency(),
            },
            inspection: InspectionConfig::default(),
            drift: DriftConfig::default(),
            active_learning: ActiveLearningConfig::default(),
            api: ApiConfig::default(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        let i = &self.inspection;
        if !(0.0..=1.0).contains(&i.min_confidence) {
            bail!("inspection.min_confidence must be in 0..1");
        }
        if !(0.0..=1.0).contains(&i.line_position) {
            bail!("inspection.line_position must be in 0..1");
        }
        if i.max_side < 64 {
            bail!("inspection.max_side must be at least 64");
        }
        if !(1..=100).contains(&i.jpeg_quality) {
            bail!("inspection.jpeg_quality must be in 1..100");
        }
        let a = &self.active_learning;
        if a.uncertain_low >= a.uncertain_high {
            bail!("active_learning.uncertain_low must be below uncertain_high");
        }
        if self.drift.baseline_frames < 10 || self.drift.window_frames < 5 {
            bail!("drift.baseline_frames >= 10 and drift.window_frames >= 5 required");
        }
        if let DetectorConfig::Roboflow { model_id, .. } = &self.detector {
            if model_id.split('/').count() != 2 {
                bail!("detector.model_id must look like `project/version`");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn example_config_parses() {
        let text = include_str!("../../config/lineside.example.toml");
        let cfg: Config = toml::from_str(text).unwrap();
        cfg.validate().unwrap();
    }

    #[test]
    fn demo_config_is_valid() {
        Config::demo().validate().unwrap();
    }

    #[test]
    fn rejects_bad_model_id() {
        let mut cfg = Config::demo();
        cfg.detector = DetectorConfig::Roboflow {
            api_url: d_api_url(),
            model_id: "no-version".into(),
            confidence: 0.2,
            timeout_ms: 1000,
        };
        assert!(cfg.validate().is_err());
    }
}
