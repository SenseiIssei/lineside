"""Thin typed client for the lineside-edge HTTP API."""

from __future__ import annotations

from typing import Any, Literal

import httpx

Verdict = Literal["ok", "nok", "all"]


class EdgeUnavailable(RuntimeError):
    """The edge node could not be reached or answered with an error."""


class EdgeClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:7480",
        token: str | None = None,
        timeout_s: float = 3.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._http = httpx.Client(
            base_url=base_url,
            headers=headers,
            timeout=timeout_s,
            transport=transport,
        )
        self.base_url = base_url

    def close(self) -> None:
        self._http.close()

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            resp = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as e:
            raise EdgeUnavailable(f"edge node at {self.base_url} not reachable: {e}") from e
        # /health answers 503 with a useful body when the node is down.
        if resp.status_code >= 400 and not (path == "/health" and resp.status_code == 503):
            detail = resp.text[:200]
            raise EdgeUnavailable(f"{method} {path} failed with {resp.status_code}: {detail}")
        return resp

    def _json(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        data = self._request(method, path, **kwargs).json()
        if not isinstance(data, dict):
            raise EdgeUnavailable(f"{path} returned unexpected JSON")
        return data

    def status(self) -> dict[str, Any]:
        return self._json("GET", "/status")

    def health(self) -> dict[str, Any]:
        return self._json("GET", "/health")

    def drift(self) -> dict[str, Any]:
        return self._json("GET", "/drift")

    def events(
        self, limit: int = 50, verdict: Verdict = "all", since_ms: int = 0
    ) -> list[dict[str, Any]]:
        params: dict[str, str | int] = {"limit": limit, "verdict": verdict, "since_ms": since_ms}
        events = self._json("GET", "/events", params=params).get("events", [])
        return [e for e in events if isinstance(e, dict)]

    def active_learning(self) -> dict[str, Any]:
        return self._json("GET", "/active-learning")

    def snapshot_jpeg(self) -> bytes:
        return self._request("GET", "/snapshot.jpg").content

    def flush_uploads(self) -> dict[str, Any]:
        return self._json("POST", "/active-learning/flush")

    def reset_drift_baseline(self) -> dict[str, Any]:
        return self._json("POST", "/drift/reset")

    def set_min_confidence(self, value: float) -> dict[str, Any]:
        return self._json("PUT", "/config/min-confidence", json={"value": value})
