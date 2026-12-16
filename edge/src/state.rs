//! State shared between the capture, inference, upload and API threads.
//!
//! Locks are held only for short copies or updates, never across I/O, so the
//! API can never stall the inference loop.

use crate::drift::DriftMonitor;
use crate::events::EventLog;
use crate::frame::Detection;
use crate::hist::Histogram;
use crate::spool::Spool;
use image::RgbImage;
use serde::Serialize;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Default)]
pub struct Counters {
    pub frames_captured: AtomicU64,
    pub frames_dropped: AtomicU64,
    pub frames_processed: AtomicU64,
    pub parts_ok: AtomicU64,
    pub parts_nok: AtomicU64,
    pub al_spooled: AtomicU64,
    pub al_uploaded: AtomicU64,
}

impl Counters {
    pub fn inc(c: &AtomicU64) {
        c.fetch_add(1, Ordering::Relaxed);
    }
    pub fn get(c: &AtomicU64) -> u64 {
        c.load(Ordering::Relaxed)
    }
}

pub struct Latency {
    /// Time spent waiting for the model.
    pub inference: Histogram,
    /// Capture to verdict, including queueing.
    pub end_to_end: Histogram,
}

#[derive(Clone, Debug, Serialize, Default)]
pub struct ComponentStatus {
    pub ok: bool,
    pub errors: u64,
    pub last_error: Option<String>,
    pub last_ok_ms: Option<u64>,
}

impl ComponentStatus {
    pub fn success(&mut self, now_ms: u64) {
        self.ok = true;
        self.last_ok_ms = Some(now_ms);
    }
    pub fn failure(&mut self, err: &anyhow::Error) {
        self.ok = false;
        self.errors += 1;
        self.last_error = Some(format!("{err:#}"));
    }
}

#[derive(Clone, Debug, Serialize, Default)]
pub struct UploaderStatus {
    pub configured: bool,
    pub online: bool,
    pub last_error: Option<String>,
    pub last_upload_ms: Option<u64>,
    pub retry_in_s: Option<u64>,
}

pub struct Snapshot {
    pub seq: u64,
    pub ts_ms: u64,
    pub image: Arc<RgbImage>,
    pub detections: Vec<Detection>,
}

pub enum UploaderCmd {
    /// New item in the spool.
    Notify,
    /// Retry now, ignoring backoff.
    Flush,
}

pub struct Runtime {
    pub min_confidence: f32,
}

pub struct Shared {
    pub camera_id: String,
    pub model: String,
    pub source_desc: String,
    pub started: Instant,
    pub shutdown: AtomicBool,
    /// Processed frames per second over the last ~2 s, as f32 bits.
    pub fps_bits: AtomicU32,
    pub counters: Counters,
    pub runtime: Mutex<Runtime>,
    pub latency: Mutex<Latency>,
    pub drift: Mutex<DriftMonitor>,
    pub events: Mutex<EventLog>,
    pub snapshot: Mutex<Option<Snapshot>>,
    pub spool: Mutex<Spool>,
    pub source: Mutex<ComponentStatus>,
    pub detector: Mutex<ComponentStatus>,
    pub uploader: Mutex<UploaderStatus>,
    pub uploader_tx: Mutex<Option<Sender<UploaderCmd>>>,
}

impl Shared {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        camera_id: String,
        model: String,
        source_desc: String,
        min_confidence: f32,
        drift: DriftMonitor,
        events: EventLog,
        spool: Spool,
    ) -> Self {
        Self {
            camera_id,
            model,
            source_desc,
            started: Instant::now(),
            shutdown: AtomicBool::new(false),
            fps_bits: AtomicU32::new(0),
            counters: Counters::default(),
            runtime: Mutex::new(Runtime { min_confidence }),
            latency: Mutex::new(Latency {
                inference: Histogram::new(Duration::from_secs(60)),
                end_to_end: Histogram::new(Duration::from_secs(60)),
            }),
            drift: Mutex::new(drift),
            events: Mutex::new(events),
            snapshot: Mutex::new(None),
            spool: Mutex::new(spool),
            source: Mutex::new(ComponentStatus::default()),
            detector: Mutex::new(ComponentStatus::default()),
            uploader: Mutex::new(UploaderStatus::default()),
            uploader_tx: Mutex::new(None),
        }
    }

    pub fn fps(&self) -> f32 {
        f32::from_bits(self.fps_bits.load(Ordering::Relaxed))
    }

    pub fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::Relaxed)
    }

    pub fn notify_uploader(&self, cmd: UploaderCmd) {
        if let Some(tx) = lock(&self.uploader_tx).as_ref() {
            let _ = tx.send(cmd);
        }
    }
}

/// Locks a mutex and recovers from poisoning. A panicked thread must not take
/// the status API down with it; the data behind these locks stays valid.
pub fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}
