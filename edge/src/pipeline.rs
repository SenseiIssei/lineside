//! Wires the node together and runs the per-frame loop.
//!
//! Threads:
//! - capture: blocks on the source, puts frames into a one-slot mailbox.
//! - inference: takes the newest frame, runs model, drift, tracking and
//!   active learning.
//! - uploader: drains the spool to Roboflow.
//! - api: serves HTTP.
//!
//! The mailbox holds one frame. If inference is slower than the camera, older
//! frames are replaced, not queued: on a line, a verdict for the part in front
//! of the camera now beats a backlog that grows without bound.

use crate::config::{ActiveLearningConfig, Config};
use crate::detect::{self, DetectInput, Detector};
use crate::drift::{DriftMonitor, DriftState};
use crate::events::EventLog;
use crate::frame::{now_ms, Detection, Frame};
use crate::source::{self, Source};
use crate::spool::{ItemMeta, Spool};
use crate::state::{lock, Counters, Shared, Snapshot, UploaderCmd};
use crate::tracker::{Tracker, Verdict};
use crate::{api, codec, imgstats, uploader};
use anyhow::{Context, Result};
use image::RgbImage;
use std::sync::atomic::Ordering;
use std::sync::mpsc::channel;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// One-slot mailbox between capture and inference.
pub struct Slot {
    inner: Mutex<(Option<Frame>, bool)>,
    cv: Condvar,
}

impl Slot {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new((None, false)),
            cv: Condvar::new(),
        }
    }

    /// Returns true if an unprocessed frame was replaced.
    pub fn put(&self, f: Frame) -> bool {
        let mut g = lock(&self.inner);
        let replaced = g.0.replace(f).is_some();
        self.cv.notify_one();
        replaced
    }

    /// Blocks until a frame arrives. `None` once closed.
    pub fn take(&self) -> Option<Frame> {
        let mut g = lock(&self.inner);
        loop {
            if let Some(f) = g.0.take() {
                return Some(f);
            }
            if g.1 {
                return None;
            }
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    pub fn close(&self) {
        lock(&self.inner).1 = true;
        self.cv.notify_all();
    }
}

impl Default for Slot {
    fn default() -> Self {
        Self::new()
    }
}

pub struct Node {
    pub shared: Arc<Shared>,
    pub api_addr: std::net::SocketAddr,
    slot: Arc<Slot>,
    server: Arc<tiny_http::Server>,
    handles: Vec<JoinHandle<()>>,
}

impl Node {
    pub fn start(cfg: Config) -> Result<Node> {
        cfg.validate()?;
        let source = source::build(&cfg.source)?;
        let detector = detect::build(&cfg.detector)?;
        log::info!("source: {}", source.describe());
        log::info!("model: {}", detector.describe());

        let al = &cfg.active_learning;
        let spool = Spool::open(
            &cfg.data_dir.join("spool"),
            al.spool_max_files,
            al.spool_max_mb << 20,
        )?;
        let events = EventLog::open(&cfg.data_dir, 2000, 20 << 20)?;
        let shared = Arc::new(Shared::new(
            cfg.camera_id.clone(),
            detector.describe(),
            source.describe(),
            cfg.inspection.min_confidence,
            DriftMonitor::new(cfg.drift.clone()),
            events,
            spool,
        ));

        let server = Arc::new(
            tiny_http::Server::http(&cfg.api.bind)
                .map_err(|e| anyhow::anyhow!("binding API to {}: {e}", cfg.api.bind))?,
        );
        let api_addr = server
            .server_addr()
            .to_ip()
            .context("API must listen on TCP")?;
        log::info!("API on http://{api_addr}");

        let slot = Arc::new(Slot::new());
        let mut handles = Vec::new();

        let (tx, rx) = channel();
        *lock(&shared.uploader_tx) = Some(tx);
        {
            let sh = shared.clone();
            let ucfg = uploader::UploaderConfig {
                api: al.upload_api.clone(),
                project: al.project.clone(),
                batch: al.batch.clone(),
            };
            handles.push(spawn("uploader", move || uploader::run(sh, rx, ucfg))?);
        }
        if !lock(&shared.spool).is_empty() {
            shared.notify_uploader(UploaderCmd::Notify);
        }

        {
            let (sh, sl) = (shared.clone(), slot.clone());
            handles.push(spawn("capture", move || capture_loop(source, sh, sl))?);
        }
        {
            let (sh, sl) = (shared.clone(), slot.clone());
            let worker = Worker::new(cfg.clone(), detector, sh);
            handles.push(spawn("inference", move || worker.run(&sl))?);
        }
        {
            let (sh, srv) = (shared.clone(), server.clone());
            let ctx = api::ApiContext::new(cfg.clone());
            handles.push(spawn("api", move || api::serve(srv, sh, ctx))?);
        }

        Ok(Node {
            shared,
            api_addr,
            slot,
            server,
            handles,
        })
    }

    /// Stops all threads and waits for them. The capture thread may sit in a
    /// blocking camera read for up to its read timeout.
    pub fn stop(self) {
        self.shared.shutdown.store(true, Ordering::Relaxed);
        self.slot.close();
        self.server.unblock();
        *lock(&self.shared.uploader_tx) = None; // disconnects the uploader channel
        for h in self.handles {
            let _ = h.join();
        }
    }
}

fn spawn(name: &str, f: impl FnOnce() + Send + 'static) -> Result<JoinHandle<()>> {
    Ok(std::thread::Builder::new().name(name.into()).spawn(f)?)
}

fn capture_loop(mut source: Box<dyn Source>, shared: Arc<Shared>, slot: Arc<Slot>) {
    while !shared.is_shutdown() {
        match source.next_frame() {
            Ok(Some(f)) => {
                Counters::inc(&shared.counters.frames_captured);
                lock(&shared.source).success(f.ts_ms);
                if slot.put(f) {
                    Counters::inc(&shared.counters.frames_dropped);
                }
            }
            Ok(None) => {
                log::info!("source finished");
                break;
            }
            Err(e) => {
                let was_ok = {
                    let mut st = lock(&shared.source);
                    let was = st.ok || st.errors == 0;
                    st.failure(&e);
                    was
                };
                if was_ok {
                    log::warn!("source error: {e:#}");
                }
                // Sources back off on their own; this guards against one that does not.
                std::thread::sleep(Duration::from_millis(200));
            }
        }
    }
    slot.close();
}

/// The inference thread. One frame at a time, in five steps; each step is a
/// method so the order reads top to bottom in `process`.
struct Worker {
    cfg: Config,
    detector: Box<dyn Detector>,
    shared: Arc<Shared>,
    tracker: Tracker,
    sampler: Sampler,
    fitter: codec::Fitter,
    /// The bytes the model gets: the camera's own JPEG or our encode. Also
    /// what goes to the labeling queue, so a sampled frame costs no extra work.
    jpeg: Vec<u8>,
    fps_mark: (Instant, u64),
}

impl Worker {
    fn new(cfg: Config, detector: Box<dyn Detector>, shared: Arc<Shared>) -> Self {
        Self {
            tracker: Tracker::new(cfg.inspection.clone()),
            sampler: Sampler::new(cfg.active_learning.clone()),
            fitter: codec::Fitter::new(),
            jpeg: Vec::with_capacity(128 * 1024),
            fps_mark: (Instant::now(), 0),
            cfg,
            detector,
            shared,
        }
    }

    fn run(mut self, slot: &Slot) {
        while let Some(frame) = slot.take() {
            if self.shared.is_shutdown() {
                break;
            }
            if let Err(e) = self.process(frame) {
                log::error!("frame processing failed: {e:#}");
            }
        }
    }

    fn process(&mut self, frame: Frame) -> Result<()> {
        let Frame {
            seq,
            captured,
            ts_ms,
            image,
            jpeg,
            truth,
        } = frame;
        let image = self.prepare(image, jpeg)?;
        let Some(dets) = self.infer(&image, truth.as_deref()) else {
            return Ok(()); // model error, already counted and logged
        };
        let min_conf = lock(&self.shared.runtime).min_confidence;
        let drifting = self.watch_drift(&image, &dets, min_conf);
        self.count_parts(seq, ts_ms, &dets, min_conf);
        self.sample_for_labeling(seq, ts_ms, &dets, drifting);
        self.publish(seq, ts_ms, captured, image, dets);
        Ok(())
    }

    /// Brings the frame to model size and fills `self.jpeg`: with the camera's
    /// own bytes when the size did not change, else with a fresh encode.
    fn prepare(&mut self, image: RgbImage, camera_jpeg: Option<Vec<u8>>) -> Result<RgbImage> {
        let insp = &self.cfg.inspection;
        let size = image.dimensions();
        let image = self.fitter.fit(image, insp.max_side)?;
        match camera_jpeg {
            Some(bytes) if image.dimensions() == size => self.jpeg = bytes,
            _ => codec::encode(&image, insp.jpeg_quality, &mut self.jpeg)?,
        }
        Ok(image)
    }

    /// Runs the model and keeps the model health and latency up to date.
    /// `None` on a model error: the frame is skipped, the line keeps running.
    fn infer(&mut self, image: &RgbImage, truth: Option<&[Detection]>) -> Option<Vec<Detection>> {
        let t0 = Instant::now();
        let result = self.detector.detect(&DetectInput {
            jpeg: &self.jpeg,
            image,
            truth,
        });
        let took = t0.elapsed();
        let mut health = lock(&self.shared.detector);
        match result {
            Ok(dets) => {
                let recovered = !health.ok && health.errors > 0;
                health.success(now_ms());
                drop(health);
                if recovered {
                    log::info!("model reachable again");
                }
                lock(&self.shared.latency).inference.record(took);
                Some(dets)
            }
            Err(e) => {
                let first = health.ok || health.errors == 0;
                health.failure(&e);
                drop(health);
                if first {
                    log::warn!("inference failed: {e:#}");
                }
                None
            }
        }
    }

    /// Feeds image and model signals to the drift monitor. True while drifting.
    fn watch_drift(&self, image: &RgbImage, dets: &[Detection], min_conf: f32) -> bool {
        let stats = imgstats::compute(image);
        let (n, sum) = dets
            .iter()
            .filter(|d| d.confidence >= min_conf)
            .fold((0u32, 0f64), |(n, s), d| (n + 1, s + d.confidence as f64));
        let mean_conf = (n > 0).then_some(sum / n as f64);
        let (raised, drifting) = {
            let mut m = lock(&self.shared.drift);
            let raised = m.update(
                [
                    Some(stats.brightness as f64),
                    Some(stats.sharpness as f64),
                    mean_conf,
                    Some(n as f64),
                ],
                now_ms(),
            );
            (raised, *m.state() == DriftState::Drift)
        };
        if raised {
            log::warn!("drift detected on {}", self.cfg.camera_id);
        }
        drifting
    }

    /// Tracks parts across frames and records one verdict per part.
    fn count_parts(&mut self, seq: u64, ts_ms: u64, dets: &[Detection], min_conf: f32) {
        for ev in self.tracker.update(seq, dets, min_conf, ts_ms) {
            let c = match ev.verdict {
                Verdict::Ok => &self.shared.counters.parts_ok,
                Verdict::Nok => &self.shared.counters.parts_nok,
            };
            Counters::inc(c);
            log::debug!("part {} {:?} ({})", ev.part_id, ev.verdict, ev.class);
            if let Err(e) = lock(&self.shared.events).push(ev) {
                log::error!("writing part event: {e:#}");
            }
        }
    }

    /// Queues the frame for labeling in Roboflow if the sampler wants it.
    fn sample_for_labeling(&mut self, seq: u64, ts_ms: u64, dets: &[Detection], drifting: bool) {
        let Some((reason, top)) = self.sampler.pick(dets, drifting) else {
            return;
        };
        let meta = ItemMeta {
            camera_id: self.cfg.camera_id.clone(),
            ts_ms,
            seq,
            reason: reason.into(),
            top_class: top.map(|d| d.class.to_string()),
            top_confidence: top.map(|d| d.confidence),
            model: self.shared.model.clone(),
        };
        match lock(&self.shared.spool).push(&self.jpeg, &meta) {
            Ok(()) => {
                Counters::inc(&self.shared.counters.al_spooled);
                self.shared.notify_uploader(UploaderCmd::Notify);
            }
            Err(e) => log::error!("spooling image: {e:#}"),
        }
    }

    /// Makes the frame visible to the API and records throughput and latency.
    fn publish(
        &mut self,
        seq: u64,
        ts_ms: u64,
        captured: Instant,
        image: RgbImage,
        detections: Vec<Detection>,
    ) {
        *lock(&self.shared.snapshot) = Some(Snapshot {
            seq,
            ts_ms,
            image: Arc::new(image),
            detections,
        });
        lock(&self.shared.latency)
            .end_to_end
            .record(captured.elapsed());
        Counters::inc(&self.shared.counters.frames_processed);

        let processed = Counters::get(&self.shared.counters.frames_processed);
        let dt = self.fps_mark.0.elapsed();
        if dt >= Duration::from_secs(2) {
            let fps = (processed - self.fps_mark.1) as f32 / dt.as_secs_f32();
            self.shared.fps_bits.store(fps.to_bits(), Ordering::Relaxed);
            self.fps_mark = (Instant::now(), processed);
        }
    }
}

/// Decides which frames go to the labeling queue. Rate limited by a token
/// bucket, so a bad hour does not flood the spool or the labelers.
struct Sampler {
    cfg: ActiveLearningConfig,
    tokens: f32,
    refilled: Instant,
    last_drift: Option<Instant>,
    last_bootstrap: Option<Instant>,
}

impl Sampler {
    fn new(cfg: ActiveLearningConfig) -> Self {
        Self {
            tokens: cfg.max_per_minute as f32,
            refilled: Instant::now(),
            last_drift: None,
            last_bootstrap: None,
            cfg,
        }
    }

    fn take_token(&mut self) -> bool {
        let rate = self.cfg.max_per_minute as f32 / 60.0;
        self.tokens = (self.tokens + self.refilled.elapsed().as_secs_f32() * rate)
            .min(self.cfg.max_per_minute as f32);
        self.refilled = Instant::now();
        if self.tokens >= 1.0 {
            self.tokens -= 1.0;
            true
        } else {
            false
        }
    }

    fn due(last: Option<Instant>, every_s: f32) -> bool {
        last.map(|t| t.elapsed().as_secs_f32() >= every_s)
            .unwrap_or(true)
    }

    fn pick<'a>(
        &mut self,
        dets: &'a [Detection],
        drifting: bool,
    ) -> Option<(&'static str, Option<&'a Detection>)> {
        if !self.cfg.enabled {
            return None;
        }
        let top = dets
            .iter()
            .max_by(|a, b| a.confidence.total_cmp(&b.confidence));
        if let Some(every) = self.cfg.bootstrap_every_s {
            if Self::due(self.last_bootstrap, every) {
                self.last_bootstrap = Some(Instant::now());
                return Some(("bootstrap", top));
            }
        }
        let (lo, hi) = (self.cfg.uncertain_low, self.cfg.uncertain_high);
        let unsure = dets
            .iter()
            .filter(|d| d.confidence >= lo && d.confidence < hi)
            .min_by(|a, b| {
                (a.confidence - 0.5)
                    .abs()
                    .total_cmp(&(b.confidence - 0.5).abs())
            });
        if let Some(d) = unsure {
            if self.take_token() {
                return Some(("uncertain", Some(d)));
            }
            return None;
        }
        if drifting
            && Self::due(self.last_drift, self.cfg.drift_sample_every_s)
            && self.take_token()
        {
            self.last_drift = Some(Instant::now());
            return Some(("drift", top));
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::BBox;

    fn d(conf: f32) -> Detection {
        Detection {
            class: "part_ok".into(),
            confidence: conf,
            bbox: BBox {
                cx: 0.5,
                cy: 0.5,
                w: 0.1,
                h: 0.1,
            },
        }
    }

    #[test]
    fn sampler_rate_limits_uncertain_frames() {
        let mut s = Sampler::new(ActiveLearningConfig {
            max_per_minute: 3,
            ..Default::default()
        });
        let picked = (0..50)
            .filter(|_| s.pick(&[d(0.45)], false).is_some())
            .count();
        assert_eq!(picked, 3, "bucket starts full, refills slowly");
    }

    #[test]
    fn confident_frames_are_not_sampled() {
        let mut s = Sampler::new(ActiveLearningConfig::default());
        assert!(s.pick(&[d(0.95)], false).is_none());
        assert!(s.pick(&[], false).is_none());
    }

    #[test]
    fn drift_samples_once_per_interval() {
        let mut s = Sampler::new(ActiveLearningConfig::default());
        assert_eq!(s.pick(&[d(0.9)], true).map(|p| p.0), Some("drift"));
        assert!(s.pick(&[d(0.9)], true).is_none());
    }

    #[test]
    fn slot_keeps_only_newest() {
        let slot = Slot::new();
        let mk = |seq| Frame {
            seq,
            captured: Instant::now(),
            ts_ms: 0,
            image: RgbImage::new(1, 1),
            jpeg: None,
            truth: None,
        };
        assert!(!slot.put(mk(1)));
        assert!(slot.put(mk(2)));
        assert_eq!(slot.take().unwrap().seq, 2);
        slot.close();
        assert!(slot.take().is_none());
    }
}
