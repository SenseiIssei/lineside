"""Server tests against a fake edge node (httpx.MockTransport), no network."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from lineside_mcp.client import EdgeClient, EdgeUnavailable
from lineside_mcp.server import build_server

NOW = int(time.time() * 1000)

STATUS = {
    "camera_id": "line-1",
    "health": {"status": "ok", "problems": []},
    "parts": {"ok": 40, "nok": 2, "nok_rate": 2 / 42},
    "fps": 15.0,
    "latency_ms": {"end_to_end": {"p99_ms": 35.0}},
    "drift_state": "stable",
    "active_learning": {"spool": {"queued": 0}},
}


class FakeEdge:
    def __init__(self) -> None:
        self.min_conf = 0.4
        self.calls: list[str] = []

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.calls.append(f"{req.method} {req.url.path}")
        match (req.method, req.url.path):
            case ("GET", "/status"):
                return httpx.Response(200, json=STATUS)
            case ("GET", "/events"):
                verdict = req.url.params.get("verdict", "all")
                events = [
                    {"part_id": i, "ts_ms": NOW - i * 1000, "verdict": "ok" if i % 5 else "nok"}
                    for i in range(1, 30)
                ]
                if verdict != "all":
                    events = [e for e in events if e["verdict"] == verdict]
                limit = int(req.url.params.get("limit", "50"))
                return httpx.Response(200, json={"events": events[:limit]})
            case ("GET", "/drift"):
                return httpx.Response(200, json={"state": "stable", "signals": []})
            case ("GET", "/snapshot.jpg"):
                return httpx.Response(200, content=b"\xff\xd8fakejpeg\xff\xd9")
            case ("PUT", "/config/min-confidence"):
                value = json.loads(req.content)["value"]
                old, self.min_conf = self.min_conf, value
                return httpx.Response(200, json={"previous": old, "value": value})
            case ("POST", "/drift/reset"):
                return httpx.Response(200, json={"state": "learning"})
        return httpx.Response(404, json={"error": "not found"})


@pytest.fixture
def fake() -> FakeEdge:
    return FakeEdge()


@pytest.fixture
def client(fake: FakeEdge) -> EdgeClient:
    return EdgeClient("http://edge", transport=httpx.MockTransport(fake))


def call(client: EdgeClient, tool: str, args: dict[str, Any] | None = None) -> Any:
    server = build_server(client)
    return asyncio.run(server.call_tool(tool, args or {}))


def structured(result: Any) -> Any:
    assert not result.is_error, result
    data = result.structured_content
    # Non-dict return values are wrapped as {"result": ...}.
    return data.get("result", data) if isinstance(data, dict) else data


def test_tools_are_registered_with_read_only_hints(client: EdgeClient) -> None:
    tools = asyncio.run(build_server(client).list_tools())
    by_name = {t.name: t for t in tools}
    assert set(by_name) == {
        "line_status", "defect_rate", "recent_parts", "diagnose_drift", "latest_frame",
        "labeling_queue", "flush_labeling_queue", "set_confidence_threshold",
        "accept_new_baseline",
    }
    assert by_name["line_status"].annotations.read_only_hint is True
    assert by_name["accept_new_baseline"].annotations.destructive_hint is True


def test_line_status_has_human_summary(client: EdgeClient) -> None:
    out = structured(call(client, "line_status"))
    assert "line-1 is OK" in out["summary"]
    assert out["status"]["parts"]["ok"] == 40


def test_recent_parts_filters_and_caps(client: EdgeClient) -> None:
    out = structured(call(client, "recent_parts", {"limit": 3, "verdict": "nok"}))
    assert len(out) == 3
    assert all(e["verdict"] == "nok" for e in out)


def test_defect_rate_uses_two_windows(client: EdgeClient) -> None:
    out = structured(call(client, "defect_rate", {"window_minutes": 1}))
    assert out["current"]["parts"] > 0
    assert 0.0 <= out["current"]["ci_low"] <= out["current"]["rate"] <= out["current"]["ci_high"]


def test_threshold_is_validated_before_calling_the_node(
    client: EdgeClient, fake: FakeEdge
) -> None:
    with pytest.raises(ToolError, match=r"between 0\.05 and 0\.95"):
        call(client, "set_confidence_threshold", {"value": 1.5})
    assert not any("min-confidence" in c for c in fake.calls)

    out = structured(call(client, "set_confidence_threshold", {"value": 0.5}))
    assert out == {"previous": 0.4, "value": 0.5}


def test_latest_frame_returns_an_image(client: EdgeClient) -> None:
    result = call(client, "latest_frame")
    assert not result.is_error
    assert result.content[0].type == "image"
    assert result.content[0].mime_type == "image/jpeg"


def test_unreachable_node_gives_a_clear_error() -> None:
    def down(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=req)

    c = EdgeClient("http://edge", transport=httpx.MockTransport(down))
    with pytest.raises(EdgeUnavailable, match="not reachable"):
        c.status()
    # The agent must see why, not a generic internal error.
    with pytest.raises(ToolError, match="not reachable"):
        call(c, "line_status")


def test_investigate_prompt_mentions_both_servers(client: EdgeClient) -> None:
    server = build_server(client)
    prompt = asyncio.run(server.get_prompt("investigate_line", {}))
    text = prompt.messages[0].content.text
    assert "line_status" in text
    assert "Roboflow MCP" in text
