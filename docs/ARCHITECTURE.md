# Architecture

## Goals, in priority order

1. **A verdict per part, on time.** Latency must stay flat when the model is
   slow; a backlog of old frames is worse than a skipped frame.
2. **Keep working when things around it fail.** Camera disconnects, the
   network drops, the inference server restarts.
3. **Say when the input changed.** A model that silently gets worse is the most
   expensive failure on a line, because nobody notices until the customer does.
4. **Small enough for any edge box.** No runtime, a few MB of RAM, no busy loops.

## Threads and data flow

| Thread | Blocks on | Does |
|---|---|---|
| capture | camera read / pacing sleep | produces `Frame`s into a one-slot mailbox |
| inference | the mailbox condvar | resize, JPEG, model call, drift, tracker, active learning, snapshot |
| uploader | a channel with timeout = backoff | drains the spool to Roboflow |
| api | `tiny_http` accept | serves JSON, metrics, the snapshot and the dashboard |

No thread polls. Shutdown closes the mailbox, unblocks the HTTP server and
drops the uploader's channel sender; every thread then returns on its own.

**One-slot mailbox instead of a queue.** If the model takes 120 ms and the
camera delivers every 66 ms, a queue grows without bound and every verdict
comes later than the last. Replacing the unprocessed frame keeps latency at
one inference time. Dropped frames are counted (`frames.dropped_while_busy`)
so the operator sees when the box is too slow for the line speed.

**Shared state.** Counters are atomics. Everything else sits behind short
mutexes that are never held across I/O: the API copies an `Arc` of the last
frame out of the lock and encodes the JPEG afterwards. A poisoned lock is
recovered, because a panic in one thread must not take the status API down.

## Components

### Sources (`edge/src/source`)
- **synthetic**: rendered conveyor with ground truth, for demos and tests.
- **mjpeg**: hand-written HTTP/1.0 client on a `TcpStream`. HTTP/1.0 rules
  out chunked encoding, which would splice chunk headers into JPEG data; the
  socket read timeout turns a silent camera into a reconnect. Frames are cut
  out by JPEG markers rather than multipart headers, which vary by vendor.
  After a stall only the newest buffered frame is decoded.
- **folder**: replay of recorded images.
- **webcam**: `nokhwa` behind a cargo feature. The camera handle lives on its
  own thread because it is not `Send` on every platform.

### Detector (`edge/src/detect`)
A trait with one method. The Roboflow implementation posts the base64 JPEG
to `/{project}/{version}` and works unchanged against a local Inference
server and the Serverless API. The key goes in the `Authorization` header,
not the URL. The server-side threshold is set below the tracker's, so
uncertain detections still reach the active learning sampler.

### Tracker (`edge/src/tracker.rs`)
Greedy IoU matching, best pairs first. Hungarian assignment only gives a
different answer when boxes overlap heavily, which singulated parts on a belt
do not; greedy is simpler to reason about on site. A track is counted once,
when its center crosses the line with at least `min_hits` observations.
Tracks born past the line are never counted, so a re-acquired part cannot be
counted twice. The verdict is a confidence-weighted vote with
`defect_vote_share` below 0.5 on purpose: a missed defect costs more than a
re-check.

### Drift monitor (`edge/src/drift.rs`)
Four signals: brightness, Laplacian-variance sharpness, mean confidence, and
detections per frame. The first N frames form a baseline (Welford, constant
memory). Afterwards the **median** of a fixed window is compared as a z-score
against the baseline, with a floor on sigma so a perfectly static scene does
not alarm on noise. An alert needs a streak over the threshold and clears
only below 0.7x the threshold. Image statistics run on a sparse grid of about
160 x 120 samples, so they cost microseconds.

The signals are picked so that the cause can be told apart: brightness means
light, sharpness means lens or focus, confidence alone means the model meets
something new. The MCP server uses that to put the root cause first.

### Active learning and spool (`pipeline.rs`, `spool.rs`, `uploader.rs`)
Frames are kept for labeling when a detection is uncertain, during drift
(one every N seconds), or in bootstrap mode. A token bucket limits the rate.
Each image is written atomically (temp file and rename) with a JSON sidecar,
bounded by count and bytes, oldest evicted first. The uploader deletes an
item only after Roboflow confirmed it. It uses the same multipart request as
the official Python SDK and redacts the key from every error message.

### API (`edge/src/api.rs`)
`tiny_http`, no async runtime. Binds to localhost by default; if
`LINESIDE_API_TOKEN` is set, write endpoints need a bearer token.

### MCP server (`mcp/`)
A thin typed client, pure analysis functions (Wilson intervals, the drift
playbook, summaries) and the tool layer. Expected failures become `ToolError`
so the agent sees "node not reachable" instead of a generic internal error.

## Trade-offs I would revisit

- **HTTP to the model.** One extra JPEG encode and a localhost round trip,
  a few ms. In exchange the node does not care which runtime or hardware
  serves the model. For a Jetson without Docker an in-process ONNX Runtime
  detector would remove it.
- **`panic = "abort"` in release.** Smaller and faster; the node is meant to
  run under a supervisor (systemd, a Windows service) that restarts it.
- **Single camera per process.** Simple and isolates failures. Several
  cameras on one box means several processes for now.
