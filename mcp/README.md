# kensa-mcp

MCP server that lets an AI agent (Claude, Cursor, Codex, ...) operate a
[kensa-edge](../edge) inspection node: line status, reject rate with
confidence intervals, drift diagnosis, the live frame and the labeling queue.

It is designed to run next to the official
[Roboflow MCP server](https://docs.roboflow.com/agents/mcp-server): kensa sees
the line, Roboflow sees the data and the models.

```bash
pip install -e ".[dev]"
KENSA_EDGE_URL=http://127.0.0.1:7480 kensa-mcp      # stdio transport
pytest && ruff check . && mypy src
```

See the main [README](../README.md) for the full setup.
