//! Local HTTP API. Read endpoints for people, dashboards and the MCP server;
//! a few write endpoints for operating the node.
//!
//! If `LINESIDE_API_TOKEN` is set, write endpoints require
//! `Authorization: Bearer <token>`. Set it whenever the API is bound to
//! anything but localhost.

use crate::config::Config;
use crate::draw;
use crate::frame::now_ms;
use crate::state::{lock, Counters, Shared, UploaderCmd};
use crate::tracker::Verdict;
use image::codecs::jpeg::JpegEncoder;
use serde_json::{json, Value};
use std::io::Read;
use std::sync::Arc;
use tiny_http::{Header, Method, Request, Response, Server};

const DASHBOARD: &str = include_str!("dashboard.html");

pub struct ApiContext {
    cfg: Config,
    token: Option<String>,
}

impl ApiContext {
    pub fn new(cfg: Config) -> Self {
        Self {
            cfg,
            token: std::env::var("LINESIDE_API_TOKEN")
                .ok()
                .filter(|t| !t.is_empty()),
        }
    }
}

pub fn serve(server: Arc<Server>, shared: Arc<Shared>, ctx: ApiContext) {
    // `incoming_requests` blocks; `Server::unblock` ends it on shutdown.
    for req in server.incoming_requests() {
        if shared.is_shutdown() {
            break;
        }
        let _ = handle(req, &shared, &ctx);
    }
}

type Resp = Response<std::io::Cursor<Vec<u8>>>;

fn header(k: &str, v: &str) -> Header {
    Header::from_bytes(k.as_bytes(), v.as_bytes()).expect("static header")
}

fn json_resp(status: u16, v: &Value) -> Resp {
    Response::from_data(serde_json::to_vec(v).unwrap_or_default())
        .with_status_code(status)
        .with_header(header("Content-Type", "application/json"))
        .with_header(header("Cache-Control", "no-store"))
}

fn error(status: u16, msg: &str) -> Resp {
    json_resp(status, &json!({ "error": msg }))
}

fn handle(mut req: Request, shared: &Shared, ctx: &ApiContext) -> std::io::Result<()> {
    let url = req.url().to_string();
    let (path, query) = url.split_once('?').unwrap_or((url.as_str(), ""));
    let method = req.method().clone();

    let is_write = !matches!(method, Method::Get | Method::Head);
    if is_write {
        if let Some(t) = &ctx.token {
            let ok = req.headers().iter().any(|h| {
                h.field.equiv("Authorization") && h.value.as_str() == format!("Bearer {t}")
            });
            if !ok {
                return req.respond(error(401, "missing or wrong bearer token"));
            }
        }
    }

    let resp = match (method, path) {
        (Method::Get, "/") => Response::from_data(DASHBOARD.as_bytes().to_vec())
            .with_header(header("Content-Type", "text/html; charset=utf-8")),
        (Method::Get, "/health") => {
            let v = health(shared);
            let code = if v["status"] == "down" { 503 } else { 200 };
            json_resp(code, &v)
        }
        (Method::Get, "/status") => json_resp(200, &status(shared)),
        (Method::Get, "/drift") => json_resp(200, &json!(lock(&shared.drift).report())),
        (Method::Get, "/events") => events(shared, query),
        (Method::Get, "/active-learning") => json_resp(200, &active_learning(shared)),
        (Method::Get, "/metrics") => Response::from_data(metrics(shared).into_bytes())
            .with_header(header("Content-Type", "text/plain; version=0.0.4")),
        (Method::Get, "/snapshot.jpg") => snapshot(shared, ctx),
        (Method::Post, "/active-learning/flush") => {
            shared.notify_uploader(UploaderCmd::Flush);
            json_resp(202, &json!({ "queued": lock(&shared.spool).len() }))
        }
        (Method::Post, "/drift/reset") => {
            lock(&shared.drift).reset();
            log::info!("drift baseline reset via API");
            json_resp(200, &json!({ "state": "learning" }))
        }
        (Method::Put, "/config/min-confidence") => set_min_conf(&mut req, shared),
        (Method::Get, _) => error(404, "not found"),
        _ => error(405, "method not allowed"),
    };
    req.respond(resp)
}

fn health(shared: &Shared) -> Value {
    let now = now_ms();
    let src = lock(&shared.source).clone();
    let det = lock(&shared.detector).clone();
    let stale = |t: Option<u64>| t.map(|t| now.saturating_sub(t) > 10_000).unwrap_or(true);
    let uptime_s = shared.started.elapsed().as_secs();
    let mut problems = Vec::new();
    if uptime_s > 10 && stale(src.last_ok_ms) {
        problems.push("no frames from the camera for 10 s");
    }
    if uptime_s > 10 && stale(det.last_ok_ms) {
        problems.push("no successful inference for 10 s");
    }
    let drifting = lock(&shared.drift).report().state == crate::drift::DriftState::Drift;
    let status = if !problems.is_empty() {
        "down"
    } else if drifting {
        "degraded"
    } else {
        "ok"
    };
    if drifting {
        problems.push("input drift detected");
    }
    json!({ "status": status, "problems": problems })
}

fn status(shared: &Shared) -> Value {
    let c = &shared.counters;
    let ok = Counters::get(&c.parts_ok);
    let nok = Counters::get(&c.parts_nok);
    let lat = lock(&shared.latency);
    let drift = lock(&shared.drift).report();
    json!({
        "camera_id": shared.camera_id,
        "model": shared.model,
        "source": shared.source_desc,
        "uptime_s": shared.started.elapsed().as_secs(),
        "health": health(shared),
        "fps": (shared.fps() * 10.0).round() / 10.0,
        "frames": {
            "captured": Counters::get(&c.frames_captured),
            "processed": Counters::get(&c.frames_processed),
            "dropped_while_busy": Counters::get(&c.frames_dropped),
        },
        "parts": {
            "ok": ok,
            "nok": nok,
            "nok_rate": if ok + nok > 0 { nok as f64 / (ok + nok) as f64 } else { 0.0 },
        },
        "latency_ms": {
            "inference": lat.inference.summary(),
            "end_to_end": lat.end_to_end.summary(),
        },
        "min_confidence": lock(&shared.runtime).min_confidence,
        "drift_state": drift.state,
        "camera": lock(&shared.source).clone(),
        "inference": lock(&shared.detector).clone(),
        "active_learning": active_learning(shared),
    })
}

fn active_learning(shared: &Shared) -> Value {
    json!({
        "spooled_total": Counters::get(&shared.counters.al_spooled),
        "uploaded_total": Counters::get(&shared.counters.al_uploaded),
        "spool": lock(&shared.spool).status(),
        "uploader": lock(&shared.uploader).clone(),
    })
}

fn query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    query
        .split('&')
        .filter_map(|kv| kv.split_once('='))
        .find(|(k, _)| *k == key)
        .map(|(_, v)| v)
}

fn events(shared: &Shared, query: &str) -> Resp {
    let limit = query_param(query, "limit")
        .and_then(|v| v.parse().ok())
        .unwrap_or(50usize)
        .min(2000);
    let since = query_param(query, "since_ms")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0u64);
    let verdict = match query_param(query, "verdict") {
        None | Some("all") => None,
        Some("ok") => Some(Verdict::Ok),
        Some("nok") => Some(Verdict::Nok),
        Some(_) => return error(400, "verdict must be ok, nok or all"),
    };
    let list = lock(&shared.events).query(since, verdict, limit);
    json_resp(200, &json!({ "events": list }))
}

fn snapshot(shared: &Shared, ctx: &ApiContext) -> Resp {
    // Copy the Arc and detections out, then draw and encode without the lock.
    let snap = lock(&shared.snapshot)
        .as_ref()
        .map(|s| (s.image.clone(), s.detections.clone(), s.seq));
    let Some((img, dets, seq)) = snap else {
        return error(503, "no frame yet");
    };
    let mut canvas = (*img).clone();
    let min_conf = lock(&shared.runtime).min_confidence;
    draw::overlay(
        &mut canvas,
        &dets,
        &ctx.cfg.inspection,
        min_conf,
        ctx.cfg.active_learning.uncertain_high,
    );
    let mut out = Vec::with_capacity(96 * 1024);
    if JpegEncoder::new_with_quality(&mut out, 80)
        .encode_image(&canvas)
        .is_err()
    {
        return error(500, "encoding failed");
    }
    Response::from_data(out)
        .with_header(header("Content-Type", "image/jpeg"))
        .with_header(header("Cache-Control", "no-store"))
        .with_header(header("X-Frame-Seq", &seq.to_string()))
}

fn set_min_conf(req: &mut Request, shared: &Shared) -> Resp {
    let mut body = String::new();
    if req
        .as_reader()
        .take(4096)
        .read_to_string(&mut body)
        .is_err()
    {
        return error(400, "unreadable body");
    }
    let v: Option<f32> = serde_json::from_str::<Value>(&body)
        .ok()
        .and_then(|v| v.get("value").and_then(|x| x.as_f64()))
        .map(|x| x as f32);
    match v {
        Some(x) if (0.05..=0.95).contains(&x) => {
            let old = std::mem::replace(&mut lock(&shared.runtime).min_confidence, x);
            log::info!("min_confidence {old} -> {x} via API");
            json_resp(200, &json!({ "previous": old, "value": x }))
        }
        _ => error(400, "body must be {\"value\": <0.05..0.95>}"),
    }
}

fn metrics(shared: &Shared) -> String {
    let c = &shared.counters;
    let lat = lock(&shared.latency);
    let inf = lat.inference.summary();
    let e2e = lat.end_to_end.summary();
    drop(lat);
    let drift = lock(&shared.drift).report();
    let spool = lock(&shared.spool).status();
    let cam = &shared.camera_id;
    let mut s = String::with_capacity(2048);
    let mut line = |name: &str, help: &str, kind: &str, value: f64| {
        s.push_str(&format!(
            "# HELP lineside_{name} {help}\n# TYPE lineside_{name} {kind}\nlineside_{name}{{camera=\"{cam}\"}} {value}\n"
        ));
    };
    line(
        "frames_processed_total",
        "Frames run through the model",
        "counter",
        Counters::get(&c.frames_processed) as f64,
    );
    line(
        "frames_dropped_total",
        "Frames replaced while inference was busy",
        "counter",
        Counters::get(&c.frames_dropped) as f64,
    );
    line(
        "parts_ok_total",
        "Parts with an OK verdict",
        "counter",
        Counters::get(&c.parts_ok) as f64,
    );
    line(
        "parts_nok_total",
        "Parts with a NOK verdict",
        "counter",
        Counters::get(&c.parts_nok) as f64,
    );
    line(
        "inference_p99_ms",
        "Inference latency p99, recent",
        "gauge",
        inf.p99_ms,
    );
    line(
        "end_to_end_p99_ms",
        "Capture to verdict latency p99, recent",
        "gauge",
        e2e.p99_ms,
    );
    line(
        "fps",
        "Processed frames per second",
        "gauge",
        shared.fps() as f64,
    );
    line(
        "drift_active",
        "1 while a drift alert is open",
        "gauge",
        (drift.state == crate::drift::DriftState::Drift) as u8 as f64,
    );
    line(
        "drift_alerts_total",
        "Drift alerts raised",
        "counter",
        drift.alerts_total as f64,
    );
    line(
        "spool_queued",
        "Images waiting for upload",
        "gauge",
        spool.queued as f64,
    );
    line(
        "al_uploaded_total",
        "Images uploaded to Roboflow",
        "counter",
        Counters::get(&c.al_uploaded) as f64,
    );
    s
}
