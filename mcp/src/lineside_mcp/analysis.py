"""Pure functions that turn raw node data into answers a person can act on.

Kept free of I/O so every rule here is unit tested.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class RateWindow:
    start_ms: int
    end_ms: int
    parts: int
    nok: int
    rate: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class RateComparison:
    current: RateWindow
    previous: RateWindow
    significant_increase: bool
    verdict: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval for a proportion.

    Better than the normal approximation for the small counts and rates near
    zero that a single line produces in a few minutes.
    """
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def rate_window(events: Iterable[dict[str, Any]], start_ms: int, end_ms: int) -> RateWindow:
    parts = nok = 0
    for e in events:
        ts = int(e.get("ts_ms", 0))
        if start_ms <= ts < end_ms:
            parts += 1
            nok += e.get("verdict") == "nok"
    lo, hi = wilson_interval(nok, parts)
    return RateWindow(start_ms, end_ms, parts, nok, nok / parts if parts else 0.0, lo, hi)


def compare_defect_rate(
    events: list[dict[str, Any]], now_ms: int, window_minutes: float
) -> RateComparison:
    """Defect rate of the last window against the window before it.

    Called significant only if the intervals do not overlap, a deliberately
    conservative rule: stopping a line for a false alarm is expensive.
    """
    w = int(window_minutes * 60_000)
    cur = rate_window(events, now_ms - w, now_ms + 1)
    prev = rate_window(events, now_ms - 2 * w, now_ms - w)
    significant = cur.parts > 0 and prev.parts > 0 and cur.ci_low > prev.ci_high
    if cur.parts == 0:
        verdict = "No parts passed the line in this window."
    elif significant:
        verdict = (
            f"NOK rate rose from {prev.rate:.1%} to {cur.rate:.1%}; "
            "the 95 % intervals do not overlap, so this is unlikely to be noise."
        )
    elif prev.parts == 0:
        verdict = (
            f"NOK rate is {cur.rate:.1%} over {cur.parts} parts; "
            "no earlier window to compare."
        )
    else:
        verdict = (
            f"NOK rate {cur.rate:.1%} vs {prev.rate:.1%} before; "
            "the difference is within normal variation."
        )
    return RateComparison(cur, prev, significant, verdict)


# What a drifting signal usually means on a real line, and what to do first.
DRIFT_PLAYBOOK: dict[str, tuple[str, str, str]] = {
    "brightness": (
        "Lighting changed: a lamp failed or dimmed, a door or skylight lets in daylight, "
        "or the camera exposure changed.",
        "The image got brighter: daylight, a new lamp, or a reflective part variant.",
        "Check the lamps and the enclosure first. If the new lighting is intended, "
        "collect images under it, retrain, then accept a new baseline.",
    ),
    "sharpness": (
        "Images got blurry: dirty or fogged lens, focus moved, or vibration.",
        "Images got sharper or noisier: focus changed or gain went up.",
        "Clean the lens and check the camera mount and focus ring before touching the model.",
    ),
    "mean_confidence": (
        "The model is less sure of itself while the image looks normal: "
        "likely a new part variant or surface the training data does not cover.",
        "The model is more confident than usual: check that the parts on the line "
        "are what the model was trained for.",
        "Review the uncertain images in the labeling queue, label them in Roboflow "
        "and train a new model version.",
    ),
    "detections_per_frame": (
        "Fewer detections per frame: line slowed down, parts missing, or the model "
        "misses parts.",
        "More detections per frame: parts bunching up, or false positives on the belt.",
        "Compare with the line speed from the PLC or the operator before changing anything.",
    ),
}


IMAGE_SIGNALS = frozenset({"brightness", "sharpness"})
MODEL_SIGNALS = frozenset({"mean_confidence", "detections_per_frame"})


def explain_drift(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Turns the node's drift report into findings, root cause first.

    If the image itself changed (light, focus), a drop in model confidence is
    almost always a consequence of it, not a second problem. Those findings are
    marked as such and sorted after the image findings, so nobody retrains a
    model to compensate for a broken lamp.
    """
    findings: list[dict[str, Any]] = []
    for s in report.get("signals", []):
        z = s.get("z")
        if not s.get("over_threshold") or z is None:
            continue
        name = s.get("name", "?")
        down, up, action = DRIFT_PLAYBOOK.get(name, ("Signal dropped.", "Signal rose.", ""))
        findings.append(
            {
                "signal": name,
                "z_score": round(float(z), 1),
                "baseline": round(float(s.get("baseline_mean", 0.0)), 3),
                "recent": None
                if s.get("recent_median") is None
                else round(float(s["recent_median"]), 3),
                "likely_cause": down if z < 0 else up,
                "first_action": action,
                "consequence_of": None,
            }
        )
    image_causes = [f["signal"] for f in findings if f["signal"] in IMAGE_SIGNALS]
    if image_causes:
        for f in findings:
            if f["signal"] in MODEL_SIGNALS:
                f["consequence_of"] = image_causes
                f["likely_cause"] = (
                    f"Most likely a consequence of the {' and '.join(image_causes)} change: "
                    "the model sees worse images. Fix the image first, then re-check."
                )
                f["first_action"] = "None on its own; resolve the image problem first."
    findings.sort(key=lambda f: (f["consequence_of"] is not None, -abs(f["z_score"])))
    return findings


def summarize_status(status: dict[str, Any]) -> str:
    """One paragraph a shift lead can read."""
    health = status.get("health", {})
    parts = status.get("parts", {})
    lat = status.get("latency_ms", {}).get("end_to_end", {})
    al = status.get("active_learning", {})
    total = int(parts.get("ok", 0)) + int(parts.get("nok", 0))
    lines = [
        f"Line {status.get('camera_id', '?')} is {str(health.get('status', '?')).upper()}.",
        f"{total} parts inspected, {parts.get('nok', 0)} rejected "
        f"({float(parts.get('nok_rate', 0.0)):.1%}).",
        f"{float(status.get('fps', 0.0)):.1f} fps, capture-to-verdict p99 "
        f"{float(lat.get('p99_ms', 0.0)):.0f} ms.",
        f"Drift: {status.get('drift_state', '?')}. "
        f"Labeling queue: {al.get('spool', {}).get('queued', 0)} images waiting.",
    ]
    problems = health.get("problems") or []
    if problems:
        lines.append("Problems: " + "; ".join(str(p) for p in problems) + ".")
    return " ".join(lines)
