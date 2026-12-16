# lineside

**An edge inspection node for a production line, built around Roboflow, that an AI agent can operate.**

A camera looks at parts on a conveyor. A Roboflow model finds them. lineside tracks
every part across frames, gives it one OK/NOK verdict when it crosses a line,
watches the input for drift, and sends the images the model is unsure about
back to Roboflow for labeling. An MCP server exposes the station to an agent.
Next to the official Roboflow MCP server, the agent can then go from "why did
rejects jump?" to "new model version trained".

```
camera (USB / phone / IP)
  │
  ▼
lineside-edge  (Rust, ~4 MB RAM)
  capture ─► 1-frame mailbox ─► inference ◄──► Roboflow Inference (local :9001 or serverless)
                                    │
                                    ├─► tracker ─► one OK/NOK verdict per part
                                    ├─► drift monitor (light, focus, model)
                                    └─► active learning ─► disk spool ─► Roboflow dataset
  HTTP API: /status /health /events /drift /metrics /snapshot.jpg + phone dashboard
  │
  ▼
lineside-mcp (Python) ◄──► AI agent ◄──► Roboflow MCP
```

## Why it exists

The hard part of computer vision in a factory is rarely the model. It is
everything around it, the 0-to-1 work of a first deployment:

| Problem on site | What lineside does |
|---|---|
| The network drops out | Images for labeling go to a bounded on-disk spool first, upload with backoff, survive restarts. |
| A lamp fails or daylight comes in | Drift monitor compares brightness, sharpness, model confidence and detections per frame against a learned baseline. A median window plus hysteresis ignores a hand passing through. |
| One bad frame flips a verdict | Each part is tracked; its verdict is a confidence-weighted vote over all frames it was seen in. |
| Inference is slower than the camera | A one-frame mailbox drops old frames instead of queueing them, so latency stays flat. |
| The model meets parts it was not trained on | Uncertain detections are sampled, rate-limited and uploaded to the Roboflow project for labeling. |
| "Is the reject rate really worse?" | The MCP server compares windows with Wilson intervals instead of reacting to noise. |
| Hand-off to the customer's team | Health endpoint, Prometheus metrics, a runbook, and a dashboard that opens on any phone. |

## Quick start (no camera, no API key)

```bash
cd edge
cargo run --release -- --demo
# open http://127.0.0.1:7480/
```

The demo runs a synthetic conveyor with a mock model. After 40 seconds the light
"fails": brightness drops, the model gets unsure and starts missing defect
marks. Watch the drift alert open, the labeling queue fill up, and
`/drift` name brightness as the cause.

Then point an agent at it:

```bash
cd mcp
python -m venv .venv && .venv/Scripts/pip install -e ".[dev]"   # bin/ on Linux/macOS
python scripts/smoke.py     # calls the tools over stdio like an agent would
```

## Real setup with Roboflow

1. **Collect data on day one.** Set `active_learning.bootstrap_every_s = 2` and
   `project = "<your-project>"`, export `ROBOFLOW_API_KEY`, run the node. It
   uploads a frame every two seconds straight into the project.
2. **Label and train** in Roboflow (auto-label helps). Classes used here:
   `part_ok`, `part_defect`.
3. **Serve the model at the edge:**
   `docker run -p 9001:9001 roboflow/roboflow-inference-server-cpu`
   and set `detector.model_id = "<project>/<version>"`. For the cloud use
   `api_url = "https://serverless.roboflow.com"`, nothing else changes.
4. **Camera:** a USB webcam (`kind = "webcam"`, build with `--features webcam`),
   or a phone running any MJPEG camera app (`kind = "mjpeg"`, `url = "http://<phone-ip>:<port>/video"`).
5. Run `lineside-edge --config config/lineside.example.toml`. Uncertain frames now flow
   back to the same project, batch `lineside-active-learning`.

### Connect an agent

`.mcp.json` in this repo registers both servers for Claude Code:

```json
{
  "mcpServers": {
    "lineside":    { "command": "lineside-mcp", "env": { "LINESIDE_EDGE_URL": "http://127.0.0.1:7480" } },
    "roboflow": { "type": "http", "url": "https://mcp.roboflow.com/mcp" }
  }
}
```

The Roboflow server signs in with OAuth on first use, so no key goes into the
file. Alternatively install the official plugin
(`claude plugin install roboflow`, see the
[Roboflow MCP docs](https://docs.roboflow.com/agents/mcp-server)).

Tools: `line_status`, `defect_rate`, `recent_parts`, `diagnose_drift`,
`latest_frame` (image), `labeling_queue`, `flush_labeling_queue`,
`set_confidence_threshold`, `accept_new_baseline`, plus the
`investigate_line` prompt. Read tools carry `readOnlyHint`; the one that
discards state carries `destructiveHint`, and the instructions tell the agent
not to change thresholds without the user's agreement.

## Measured

Windows 11, release build, synthetic camera (rendering included):

| | demo, 15 fps, model sim 25 ms | 60 fps, instant model |
|---|---|---|
| Private memory | 4.3 MB | 3.5 MB |
| CPU (all cores) | 0.18 % | 0.86 % |
| Capture to verdict, p99 | 28.5 ms | 2.4 ms (p50 1.5 ms) |

The second column is the node's own cost: everything except the model.
Binary 4.8 MB, no runtime. Per-stage numbers for real camera frames up to
1080p are in [ARCHITECTURE.md](docs/ARCHITECTURE.md#image-path-edgesrccodecrs)
(`cargo run --release --example stages`).

With a real model the inference call dominates; `/status` reports inference
and end-to-end p50/p95/p99 separately so you can tell which side is slow.

## Repository

```
edge/     Rust edge node (library + binary), 52 tests incl. an end-to-end test over HTTP
mcp/      Python MCP server, 19 tests, mypy --strict, ruff
config/   example configuration
docs/     ARCHITECTURE.md (design and trade-offs), RUNBOOK.md (operations and hand-off)
```

```bash
cd edge && cargo test && cargo clippy --all-targets
cd mcp  && pytest && ruff check . && mypy src
```

## Status and next steps

Working: everything above, tested against the synthetic line and the Roboflow
response format. Next, in the order a customer would need them:

- In-process ONNX/TensorRT runtime behind the same `Detector` trait for Jetson
  devices without Docker.
- Multiple cameras per node (one pipeline per camera, shared spool and API).
- Push verdicts to the PLC (OPC UA or digital I/O) so the line can actually reject.
- Roboflow Workflows as an alternative detector target.

## License

MIT
