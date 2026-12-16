"""MCP server exposing a lineside edge node to an AI agent.

Pairs with the official Roboflow MCP server: this one sees the line (verdicts,
drift, the labeling queue), Roboflow's sees the data and models (labeling,
training, versions). Together an agent can run the whole loop from "why did
the reject rate jump?" to "new model version deployed".

Read tools are marked read-only. Write tools are few, validated by the node,
and the one that discards state says so in its annotations.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from typing import Any, Literal, TypeVar

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from . import analysis
from .client import EdgeClient, EdgeUnavailable

READ = ToolAnnotations(read_only_hint=True, open_world_hint=False)

T = TypeVar("T")


def _edge(call: Callable[[], T]) -> T:
    """Runs a node call and turns expected failures into a `ToolError`.

    The SDK only shows the agent the message of a `ToolError`; any other
    exception becomes a generic "internal error". "The node is offline" is an
    answer the agent can act on, so it must get through.
    """
    try:
        return call()
    except EdgeUnavailable as e:
        raise ToolError(str(e)) from e

INSTRUCTIONS = """\
Tools for one visual inspection station (camera + model + tracker) on a production line.
Start with line_status. If health is not ok, use diagnose_drift and latest_frame before
changing anything. Never change thresholds or accept a new baseline without the user's
explicit agreement: these change which parts get rejected."""


def build_server(client: EdgeClient) -> MCPServer:
    mcp = MCPServer("lineside", instructions=INSTRUCTIONS)

    @mcp.tool(annotations=READ)
    def line_status() -> dict[str, Any]:
        """Health, counts, reject rate, latency, drift state and labeling queue of the line."""
        status = _edge(client.status)
        return {"summary": analysis.summarize_status(status), "status": status}

    @mcp.tool(annotations=READ)
    def defect_rate(window_minutes: float = 15.0) -> dict[str, Any]:
        """Reject (NOK) rate of the last window vs. the window before, with 95 % intervals.

        Use this to answer "did quality get worse?" without reacting to noise.
        """
        if not 1 <= window_minutes <= 24 * 60:
            raise ToolError("window_minutes must be between 1 and 1440")
        now = int(time.time() * 1000)
        since = now - int(2 * window_minutes * 60_000)
        events = _edge(lambda: client.events(limit=2000, since_ms=since))
        return analysis.compare_defect_rate(events, now, window_minutes).as_dict()

    @mcp.tool(annotations=READ)
    def recent_parts(
        limit: int = 20, verdict: Literal["ok", "nok", "all"] = "all"
    ) -> list[dict[str, Any]]:
        """The latest inspected parts, newest first, with verdict, class and confidence."""
        return _edge(lambda: client.events(limit=max(1, min(limit, 200)), verdict=verdict))

    @mcp.tool(annotations=READ)
    def diagnose_drift() -> dict[str, Any]:
        """Explains which input signals drifted, the likely physical cause and the first action."""
        report = _edge(client.drift)
        findings = analysis.explain_drift(report)
        return {
            "state": report.get("state"),
            "alert_since_ms": report.get("alert_since_ms"),
            "findings": findings,
            "note": "No signal outside its normal range." if not findings else None,
        }

    @mcp.tool(annotations=READ)
    def latest_frame() -> Image:
        """The newest camera frame with boxes: green OK, red defect, yellow uncertain,
        blue the counting line."""
        return Image(data=_edge(client.snapshot_jpeg), format="jpeg")

    @mcp.tool(annotations=READ)
    def labeling_queue() -> dict[str, Any]:
        """Images the node selected for labeling (uncertain, drift, bootstrap) and whether
        they reached the Roboflow project."""
        return _edge(client.active_learning)

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=False, idempotent_hint=True
        )
    )
    def flush_labeling_queue() -> dict[str, Any]:
        """Retry uploading queued images to Roboflow now, e.g. after the network is back."""
        return _edge(client.flush_uploads)

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=False, idempotent_hint=True
        )
    )
    def set_confidence_threshold(value: float) -> dict[str, Any]:
        """Set the minimum detection confidence (0.05 to 0.95) the tracker uses.

        Changes which parts get rejected. Only call after the user agreed to the new value.
        """
        if not 0.05 <= value <= 0.95:
            raise ToolError("value must be between 0.05 and 0.95")
        return _edge(lambda: client.set_min_confidence(value))

    @mcp.tool(
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=True, idempotent_hint=False
        )
    )
    def accept_new_baseline() -> dict[str, Any]:
        """Discard the drift baseline and learn the current scene as normal.

        Only after the user confirmed the change is intended (e.g. new lighting installed).
        Accepting a broken lamp as normal would hide the problem.
        """
        return _edge(client.reset_drift_baseline)

    @mcp.prompt()
    def investigate_line() -> str:
        """Step-by-step triage of a line that looks wrong."""
        return """\
Investigate the inspection line and report back in plain language.

1. Call line_status. Note health, reject rate and drift state.
2. Call defect_rate(15) to see whether the reject rate really changed.
3. If drift is reported, call diagnose_drift and latest_frame, and compare what you
   see with the likely causes.
4. Call labeling_queue. If images are queued but not uploaded, say why (network,
   missing project) and offer flush_labeling_queue.
5. If the Roboflow MCP server is connected: look at the images of the batch
   "lineside-active-learning" in the project, and propose labeling them and training
   a new version. Do not start a training run without the user's agreement.
6. Finish with: what happened, the evidence, what you recommend, and what needs a
   person on site (lamps, lens, mount).
Do not change thresholds or accept a new baseline unless the user explicitly asks."""

    return mcp


def main() -> None:
    # stdout belongs to the protocol and stderr shows up in the agent's logs:
    # one line per HTTP request would drown everything else.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    client = EdgeClient(
        base_url=os.environ.get("LINESIDE_EDGE_URL", "http://127.0.0.1:7480"),
        token=os.environ.get("LINESIDE_API_TOKEN") or None,
    )
    try:
        build_server(client).run("stdio")
    finally:
        client.close()


if __name__ == "__main__":
    main()
