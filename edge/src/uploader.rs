//! Drains the spool into a Roboflow project for labeling.
//!
//! The thread sleeps on a channel: it wakes when the pipeline spools an image,
//! when someone asks for a flush, or when a retry is due. No polling loop.
//! Failures back off exponentially up to five minutes.

use crate::frame::now_ms;
use crate::rng::XorShift;
use crate::spool::{ItemMeta, SpoolItem};
use crate::state::{lock, Counters, Shared, UploaderCmd};
use anyhow::{anyhow, Context, Result};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::Arc;
use std::time::Duration;

const MAX_BACKOFF: Duration = Duration::from_secs(300);

pub struct UploaderConfig {
    pub api: String,
    pub project: Option<String>,
    pub batch: String,
}

pub fn run(shared: Arc<Shared>, rx: Receiver<UploaderCmd>, cfg: UploaderConfig) {
    let key = std::env::var("ROBOFLOW_API_KEY")
        .ok()
        .filter(|k| !k.is_empty());
    let target = match (&cfg.project, &key) {
        (Some(p), Some(k)) => Some((p.clone(), k.clone())),
        _ => None,
    };
    {
        let mut st = lock(&shared.uploader);
        st.configured = target.is_some();
        if target.is_none() {
            st.last_error =
                Some("no project or ROBOFLOW_API_KEY: images stay in the local spool".into());
        }
    }
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(30)))
        .http_status_as_error(false)
        .build()
        .into();
    let mut rng = XorShift::new(now_ms() | 1);
    let mut backoff: Option<Duration> = None;

    loop {
        let wait = backoff.unwrap_or(Duration::from_secs(3600));
        match rx.recv_timeout(wait) {
            Ok(UploaderCmd::Flush) => backoff = None,
            Ok(UploaderCmd::Notify) => {
                if backoff.is_some() {
                    // Still backing off; the item waits in the spool.
                    continue;
                }
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
        if shared.is_shutdown() {
            break;
        }
        let Some((project, key)) = &target else {
            continue;
        };

        loop {
            let Some(item) = lock(&shared.spool).oldest() else {
                break;
            };
            match upload(&agent, &cfg, project, key, &item, &mut rng) {
                Ok(()) => {
                    lock(&shared.spool).complete(&item);
                    Counters::inc(&shared.counters.al_uploaded);
                    let mut st = lock(&shared.uploader);
                    st.online = true;
                    st.last_error = None;
                    st.last_upload_ms = Some(now_ms());
                    st.retry_in_s = None;
                    backoff = None;
                }
                Err(e) => {
                    let next = backoff
                        .map(|b| (b * 2).min(MAX_BACKOFF))
                        .unwrap_or(Duration::from_secs(5));
                    log::warn!("upload failed, retry in {}s: {e:#}", next.as_secs());
                    let mut st = lock(&shared.uploader);
                    st.online = false;
                    st.last_error = Some(format!("{e:#}"));
                    st.retry_in_s = Some(next.as_secs());
                    backoff = Some(next);
                    break;
                }
            }
            if shared.is_shutdown() {
                return;
            }
        }
    }
}

/// Multipart upload, same request the official Python SDK makes:
/// `POST {api}/dataset/{project}/upload` with `name`, `split`, `metadata`, `file`.
fn upload(
    agent: &ureq::Agent,
    cfg: &UploaderConfig,
    project: &str,
    key: &str,
    item: &SpoolItem,
    rng: &mut XorShift,
) -> Result<()> {
    let jpeg =
        std::fs::read(&item.jpg).with_context(|| format!("reading {}", item.jpg.display()))?;
    let meta_raw = std::fs::read(&item.meta)?;
    let meta: ItemMeta = serde_json::from_slice(&meta_raw)?;
    let name = item
        .jpg
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("frame.jpg")
        .to_string();

    let boundary = format!("lineside{:016x}", rng.next_u64());
    let mut body = Vec::with_capacity(jpeg.len() + 1024);
    let mut field = |name: &str, value: &str| {
        body.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").as_bytes(),
        );
    };
    field("name", &name);
    field("split", "train");
    let tags = serde_json::json!({
        "camera_id": meta.camera_id,
        "reason": meta.reason,
        "model": meta.model,
        "top_class": meta.top_class,
        "top_confidence": meta.top_confidence,
    });
    field("metadata", &tags.to_string());
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\nContent-Type: image/jpeg\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(&jpeg);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    // The dataset API takes the key as a query parameter; it only goes to
    // api.roboflow.com over TLS and is never logged here.
    let url = format!(
        "{}/dataset/{}/upload?api_key={}&batch={}&tag={}",
        cfg.api.trim_end_matches('/'),
        project,
        key,
        enc(&cfg.batch),
        enc(&meta.reason)
    );
    let mut resp = agent
        .post(&url)
        .content_type(format!("multipart/form-data; boundary={boundary}"))
        .send(&body[..])
        .map_err(|e| anyhow!("upload request failed: {}", redact(&e.to_string(), key)))?;
    let status = resp.status();
    let text = resp.body_mut().read_to_string().unwrap_or_default();
    if !status.is_success() {
        let snippet: String = text.chars().take(200).collect();
        return Err(anyhow!(
            "roboflow answered {status}: {}",
            redact(&snippet, key)
        ));
    }
    let v: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
    let flag = |k: &str| v.get(k).and_then(|s| s.as_bool()) == Some(true);
    if flag("success") || flag("duplicate") {
        Ok(())
    } else {
        Err(anyhow!(
            "unexpected upload response: {}",
            redact(&text, key)
        ))
    }
}

fn enc(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                (b as char).to_string()
            }
            _ => format!("%{b:02X}"),
        })
        .collect()
}

fn redact(s: &str, key: &str) -> String {
    if key.is_empty() {
        s.to_string()
    } else {
        s.replace(key, "***")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_encoding() {
        assert_eq!(
            enc("lineside-active learning/1"),
            "lineside-active%20learning%2F1"
        );
    }

    #[test]
    fn redacts_key_from_errors() {
        assert_eq!(
            redact("GET /x?api_key=abc123 failed", "abc123"),
            "GET /x?api_key=*** failed"
        );
    }
}
