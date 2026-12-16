//! Roboflow object detection over HTTP.
//!
//! The same request works against a self-hosted Inference server
//! (`http://localhost:9001`) and the Serverless API
//! (`https://serverless.roboflow.com`), so moving a site from cloud to edge is
//! a one-line config change. The API key travels in the `Authorization`
//! header, never in the URL, so it does not end up in proxy or server logs.

use super::{DetectInput, Detector};
use crate::frame::{BBox, Classes, Detection};
use anyhow::{anyhow, bail, Context, Result};
use base64::Engine;
use serde::Deserialize;
use std::borrow::Cow;
use std::io::Read;
use std::time::Duration;

pub struct Roboflow {
    agent: ureq::Agent,
    url: String,
    auth: Option<String>,
    model_id: String,
    body: String,
    response: String,
    classes: Classes,
}

impl Roboflow {
    pub fn new(api_url: &str, model_id: &str, confidence: f32, timeout_ms: u64) -> Result<Self> {
        let key = std::env::var("ROBOFLOW_API_KEY")
            .ok()
            .filter(|k| !k.is_empty());
        let is_cloud = !api_url.contains("localhost") && !api_url.contains("127.0.0.1");
        if key.is_none() && is_cloud {
            bail!("ROBOFLOW_API_KEY is not set, the Serverless API needs it");
        }
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_millis(timeout_ms)))
            .http_status_as_error(false)
            .build()
            .into();
        Ok(Self {
            agent,
            url: format!(
                "{}/{}?confidence={}&format=json",
                api_url.trim_end_matches('/'),
                model_id,
                confidence
            ),
            auth: key.map(|k| format!("Bearer {k}")),
            model_id: model_id.to_string(),
            body: String::with_capacity(128 * 1024),
            response: String::with_capacity(4 * 1024),
            classes: Classes::default(),
        })
    }
}

impl Detector for Roboflow {
    fn detect(&mut self, input: &DetectInput) -> Result<Vec<Detection>> {
        // The legacy-compatible endpoint takes the base64 image as the raw body.
        // The buffer is reused between frames.
        self.body.clear();
        base64::engine::general_purpose::STANDARD.encode_string(input.jpeg, &mut self.body);

        let mut req = self
            .agent
            .post(&self.url)
            .content_type("application/x-www-form-urlencoded");
        if let Some(a) = &self.auth {
            req = req.header("Authorization", a);
        }
        let mut resp = req
            .send(self.body.as_str())
            .context("inference request failed")?;
        let status = resp.status();
        self.response.clear();
        resp.body_mut()
            .as_reader()
            .take(1 << 20)
            .read_to_string(&mut self.response)
            .context("reading inference response")?;
        if !status.is_success() {
            let snippet: String = self.response.chars().take(200).collect();
            return Err(anyhow!("inference server answered {status}: {snippet}"));
        }
        parse_response(&self.response, &mut self.classes)
    }

    fn describe(&self) -> String {
        format!("roboflow model {}", self.model_id)
    }
}

#[derive(Deserialize)]
struct Response<'a> {
    image: ImageSize,
    #[serde(default, borrow)]
    predictions: Vec<Prediction<'a>>,
}

#[derive(Deserialize)]
struct ImageSize {
    width: f32,
    height: f32,
}

#[derive(Deserialize)]
struct Prediction<'a> {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    confidence: f32,
    /// Borrowed from the response text unless it contains escapes.
    #[serde(borrow)]
    class: Cow<'a, str>,
}

/// Converts a Roboflow detection response (pixel coordinates, box centers) to
/// normalized detections. Class names come from `classes`, so after the first
/// frame parsing allocates nothing per detection.
pub fn parse_response(text: &str, classes: &mut Classes) -> Result<Vec<Detection>> {
    let r: Response = serde_json::from_str(text).context("unexpected inference response")?;
    if r.image.width <= 0.0 || r.image.height <= 0.0 {
        bail!("inference response has no image size");
    }
    Ok(r.predictions
        .into_iter()
        .map(|p| Detection {
            class: classes.get(&p.class),
            confidence: p.confidence,
            bbox: BBox {
                cx: p.x / r.image.width,
                cy: p.y / r.image.height,
                w: p.width / r.image.width,
                h: p.height / r.image.height,
            },
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_roboflow_response() {
        let json = r#"{
            "time": 0.031,
            "image": {"width": 640, "height": 480},
            "predictions": [
                {"x": 320, "y": 240, "width": 64, "height": 96, "confidence": 0.91,
                 "class": "part_ok", "class_id": 0, "detection_id": "a1"}
            ]
        }"#;
        let d = parse_response(json, &mut Classes::default()).unwrap();
        assert_eq!(d.len(), 1);
        assert_eq!(&*d[0].class, "part_ok");
        assert!((d[0].bbox.cx - 0.5).abs() < 1e-6);
        assert!((d[0].bbox.w - 0.1).abs() < 1e-6);
        assert!((d[0].bbox.h - 0.2).abs() < 1e-6);
    }

    #[test]
    fn empty_predictions_are_fine() {
        let d = parse_response(
            r#"{"image":{"width":10,"height":10},"predictions":[]}"#,
            &mut Classes::default(),
        )
        .unwrap();
        assert!(d.is_empty());
    }

    #[test]
    fn rejects_garbage() {
        assert!(parse_response("<html>502</html>", &mut Classes::default()).is_err());
    }
}
