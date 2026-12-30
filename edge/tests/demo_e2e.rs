//! End to end: synthetic conveyor -> mock model -> tracker -> drift -> API.
//! Runs the real threads and talks to the real HTTP API.

use lineside_edge::config::{DetectorConfig, DriftConfig, SourceConfig};
use lineside_edge::{Config, Node};
use std::time::{Duration, Instant};

fn get_json(addr: &std::net::SocketAddr, path: &str) -> serde_json::Value {
    let mut resp = ureq::get(&format!("http://{addr}{path}"))
        .call()
        .expect("request");
    resp.body_mut().read_json().expect("json")
}

#[test]
fn conveyor_demo_counts_parts_and_detects_lighting_drift() {
    let data_dir = std::env::temp_dir().join(format!("lineside-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data_dir);

    let mut cfg = Config::demo();
    cfg.data_dir = data_dir.clone();
    cfg.api.bind = "127.0.0.1:0".into();
    cfg.source = SourceConfig::Synthetic {
        fps: 30.0,
        defect_rate: 0.5,
        // Late enough that a slow CI runner (8 fps seen) has its 40 baseline frames
        // before the light changes, otherwise it learns the dimmed light as normal.
        lighting_drop_after_s: Some(10.0),
        seed: 5,
    };
    cfg.detector = DetectorConfig::Mock { latency_ms: 2 };
    cfg.drift = DriftConfig {
        baseline_frames: 40,
        window_frames: 12,
        z_threshold: 3.0,
        alert_after_frames: 4,
    };

    let node = Node::start(cfg).expect("node starts");
    let addr = node.api_addr;

    // Wait for parts to be counted (first part crosses the line after ~2.5 s) and
    // for the brightness alert itself: the belt fills up after the baseline, so
    // detections per frame may raise the drift state before the light changes.
    let deadline = Instant::now() + Duration::from_secs(40);
    let mut status;
    loop {
        status = get_json(&addr, "/status");
        let parts =
            status["parts"]["ok"].as_u64().unwrap() + status["parts"]["nok"].as_u64().unwrap();
        let dimmed = get_json(&addr, "/drift")["signals"][0]["over_threshold"] == true;
        if parts >= 2 && dimmed && status["drift_state"] == "drift" {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "timed out, last status: {status:#}"
        );
        std::thread::sleep(Duration::from_millis(250));
    }

    let drift = get_json(&addr, "/drift");
    let brightness = &drift["signals"][0];
    assert_eq!(brightness["name"], "brightness");
    assert_eq!(brightness["over_threshold"], true, "{drift:#}");

    let events = get_json(&addr, "/events?limit=10");
    assert!(!events["events"].as_array().unwrap().is_empty());

    let health = ureq::get(&format!("http://{addr}/health"))
        .call()
        .expect("health");
    assert_eq!(health.status(), 200, "drift is degraded, not down");

    let snap = ureq::get(&format!("http://{addr}/snapshot.jpg"))
        .call()
        .expect("snapshot")
        .body_mut()
        .read_to_vec()
        .unwrap();
    assert_eq!(&snap[..2], &[0xFF, 0xD8], "snapshot is a JPEG");

    // Without a project/key the uploader keeps images in the local spool.
    let al = get_json(&addr, "/active-learning");
    assert_eq!(al["uploader"]["configured"], false);

    let lat = &status["latency_ms"]["end_to_end"];
    assert!(lat["p99_ms"].as_f64().unwrap() < 500.0, "{lat}");

    node.stop();
    let _ = std::fs::remove_dir_all(&data_dir);
}

#[test]
fn write_endpoints_validate_input() {
    let data_dir = std::env::temp_dir().join(format!("lineside-e2e-w-{}", std::process::id()));
    let mut cfg = Config::demo();
    cfg.data_dir = data_dir.clone();
    cfg.api.bind = "127.0.0.1:0".into();
    let node = Node::start(cfg).expect("node starts");
    let base = format!("http://{}", node.api_addr);

    let agent: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .build()
        .into();
    let bad = agent
        .put(&format!("{base}/config/min-confidence"))
        .content_type("application/json")
        .send("{\"value\": 2}")
        .unwrap();
    assert_eq!(bad.status(), 400);
    let good = agent
        .put(&format!("{base}/config/min-confidence"))
        .content_type("application/json")
        .send("{\"value\": 0.55}")
        .unwrap();
    assert_eq!(good.status(), 200);
    assert_eq!(
        get_json(&node.api_addr, "/status")["min_confidence"]
            .as_f64()
            .unwrap() as f32,
        0.55
    );

    let reset = agent
        .post(&format!("{base}/drift/reset"))
        .send_empty()
        .unwrap();
    assert_eq!(reset.status(), 200);

    node.stop();
    let _ = std::fs::remove_dir_all(&data_dir);
}
