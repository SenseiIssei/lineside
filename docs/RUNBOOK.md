# Runbook

For the people who keep the station running after hand-off.

## Daily check

Open `http://<node>:7480/` on a phone (bind the API to `0.0.0.0:7480` and set
`LINESIDE_API_TOKEN` first). Green **OK** means: frames arrive, the model answers,
the input looks like the baseline.

Or from a shell:

```bash
curl -s http://127.0.0.1:7480/health
```

| `status` | Meaning | Action |
|---|---|---|
| `ok` | All good | none |
| `degraded` | Input drift: the scene changed | see "Drift alert" |
| `down` (HTTP 503) | No frames or no inference for 10 s | see the `problems` list |

## Symptoms

| Symptom | Likely cause | What to do |
|---|---|---|
| `no frames from the camera` | cable, power, phone app closed, wrong IP | Check `/status` -> `camera.last_error`. The node reconnects on its own with backoff up to 30 s. |
| `no successful inference` | Inference container stopped, wrong `model_id`, key missing | `docker ps`; `/status` -> `inference.last_error` shows the server's answer. |
| Drift alert, `brightness` | lamp failed, daylight, exposure changed | Fix the light. If the new light is intended: collect images, retrain, then `POST /drift/reset`. |
| Drift alert, `sharpness` | dirty lens, focus ring moved, vibration | Clean, refocus, check the mount. |
| Drift alert, only `mean_confidence` | new part variant or surface | Label the queued images in Roboflow, train a new version, update `model_id`. |
| `dropped_while_busy` keeps rising | model slower than the camera | Lower `max_fps`, use a smaller model, or a GPU. Verdicts stay correct, but each part is seen in fewer frames. |
| Labeling queue grows, `uploader.online = false` | network down | Nothing: images wait on disk (bounded). `POST /active-learning/flush` retries immediately once the network is back. |
| Reject rate jumped | real quality problem, or drift | Check `/drift` first. A stable scene plus more rejects means the parts really changed: tell quality. |

## Changing the reject threshold

```bash
curl -X PUT -H "Authorization: Bearer $LINESIDE_API_TOKEN" \
     -d '{"value": 0.5}' http://127.0.0.1:7480/config/min-confidence
```

Runtime only; put the value into the config file too, or it resets on restart.
Agree on it with quality first: it decides which parts get rejected.

## Files

| Path | Content | Bound |
|---|---|---|
| `lineside-data/parts.jsonl` | one line per part verdict | rotates at 20 MB, keeps one old file |
| `lineside-data/spool/` | images waiting for upload | `spool_max_files`, `spool_max_mb` |

## Monitoring

`GET /metrics` serves Prometheus text: throughput, verdict counters, p99
latencies, drift state, spool size. Alert on `lineside_drift_active == 1` for
more than 10 minutes and on `/health` returning 503.

## Hand-off checklist

- [ ] Config committed, API key only in the environment
- [ ] Node runs as a service and restarts on failure
- [ ] Baseline learned under normal production light
- [ ] Line position checked on the dashboard (blue line) against the real reject gate
- [ ] Quality agreed on `min_confidence` and `defect_vote_share`
- [ ] Customer team saw one drift alert and knows where this runbook is
