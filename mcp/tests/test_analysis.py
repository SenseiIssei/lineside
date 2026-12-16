from lineside_mcp import analysis


def ev(ts_ms: int, verdict: str) -> dict[str, object]:
    return {"ts_ms": ts_ms, "verdict": verdict}


def test_wilson_contains_point_estimate_and_stays_in_unit_interval() -> None:
    for k, n in [(0, 10), (1, 10), (5, 10), (10, 10), (3, 1000)]:
        lo, hi = analysis.wilson_interval(k, n)
        assert 0.0 <= lo <= k / n <= hi <= 1.0


def test_wilson_known_value() -> None:
    # 5 of 10: the textbook Wilson interval is about 0.237 .. 0.763.
    lo, hi = analysis.wilson_interval(5, 10)
    assert abs(lo - 0.2366) < 1e-3
    assert abs(hi - 0.7634) < 1e-3


def test_wilson_empty_is_uninformative() -> None:
    assert analysis.wilson_interval(0, 0) == (0.0, 1.0)


def test_clear_increase_is_significant() -> None:
    now = 10 * 60_000
    events = [ev(now - 8 * 60_000 + i, "ok") for i in range(100)]  # previous window: 0 %
    events += [ev(now - 2 * 60_000 + i, "nok" if i % 2 else "ok") for i in range(100)]  # 50 %
    c = analysis.compare_defect_rate(events, now, window_minutes=5)
    assert c.previous.parts == 100 and c.previous.nok == 0
    assert c.current.parts == 100 and c.current.nok == 50
    assert c.significant_increase
    assert "rose" in c.verdict


def test_small_samples_are_not_called_significant() -> None:
    now = 10 * 60_000
    events = [ev(now - 8 * 60_000, "ok"), ev(now - 8 * 60_000 + 1, "ok")]
    events += [ev(now - 60_000, "nok"), ev(now - 60_000 + 1, "ok")]
    c = analysis.compare_defect_rate(events, now, window_minutes=5)
    assert not c.significant_increase
    assert "normal variation" in c.verdict


def test_empty_window() -> None:
    c = analysis.compare_defect_rate([], 1_000_000, 5)
    assert c.current.parts == 0
    assert "No parts" in c.verdict


def test_explain_drift_orders_by_strength_and_picks_direction() -> None:
    report = {
        "state": "drift",
        "signals": [
            {"name": "brightness", "z": -18.0, "over_threshold": True,
             "baseline_mean": 108.0, "recent_median": 49.0},
            {"name": "sharpness", "z": 0.4, "over_threshold": False,
             "baseline_mean": 900.0, "recent_median": 880.0},
            {"name": "mean_confidence", "z": -4.2, "over_threshold": True,
             "baseline_mean": 0.94, "recent_median": 0.77},
        ],
    }
    f = analysis.explain_drift(report)
    assert [x["signal"] for x in f] == ["brightness", "mean_confidence"]
    assert "lamp" in f[0]["likely_cause"]
    # Confidence dropped because the light did: not a model problem.
    assert f[1]["consequence_of"] == ["brightness"]
    assert "consequence" in f[1]["likely_cause"]


def test_confidence_drop_alone_points_at_the_model() -> None:
    report = {"signals": [
        {"name": "mean_confidence", "z": -6.0, "over_threshold": True,
         "baseline_mean": 0.93, "recent_median": 0.70},
    ]}
    f = analysis.explain_drift(report)
    assert f[0]["consequence_of"] is None
    assert "variant" in f[0]["likely_cause"]


def test_root_cause_sorts_before_stronger_consequence() -> None:
    report = {"signals": [
        {"name": "detections_per_frame", "z": -30.0, "over_threshold": True},
        {"name": "sharpness", "z": -4.0, "over_threshold": True},
    ]}
    f = analysis.explain_drift(report)
    assert [x["signal"] for x in f] == ["sharpness", "detections_per_frame"]


def test_explain_drift_ignores_signals_without_z() -> None:
    assert analysis.explain_drift({"signals": [{"name": "brightness", "z": None,
                                                "over_threshold": True}]}) == []


def test_summary_mentions_the_essentials() -> None:
    s = analysis.summarize_status({
        "camera_id": "line-1",
        "health": {"status": "degraded", "problems": ["input drift detected"]},
        "parts": {"ok": 90, "nok": 10, "nok_rate": 0.1},
        "fps": 14.8,
        "latency_ms": {"end_to_end": {"p99_ms": 41.2}},
        "drift_state": "drift",
        "active_learning": {"spool": {"queued": 7}},
    })
    assert "line-1 is DEGRADED" in s
    assert "100 parts" in s and "10.0%" in s
    assert "41 ms" in s
    assert "7 images" in s
    assert "input drift detected" in s
