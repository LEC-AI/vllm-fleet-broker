# vllm-fleet-broker

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Single-gate scheduler for multi-node [vLLM](https://github.com/vllm-project/vllm)
serving. Places models on nodes by VRAM + priority, drives the wake/sleep/start/stop
lifecycle via per-node agents, and exposes two entry points — queued tasks and
synchronous leases — for whatever wants GPU compute.

## What it is

A central service that owns:

1. **Which model is loaded on which node**, and in what state (cold / warming / awake / sleeping).
2. **Where to place a new request**, based on free VRAM, current load, and the requester's priority.
3. **Lifecycle commands** — start, stop, sleep, wake — issued via a small per-node agent.
4. **An optional cloud escape hatch** (OpenRouter) for overflow, off by default.

vllm-fleet-broker is a **scheduler**. It does not run inference itself — vLLM does.

## Repo layout

```
broker/         The scheduler service. FastAPI, Postgres-backed task queue,
                placement engine, lifecycle manager, watchdog, cloud guard.
node-agent/     The per-node systemd service that the broker talks HTTP to.
                Thin adapter over pynvml + systemctl + vLLM admin endpoints.
scripts/        precommit-scrub.sh — generic OSS-hygiene gate.
```

## Architecture in one diagram

```
              ┌─ POST /tasks ──┐         ┌── POST /allocate ──┐
              ▼                ▼         ▼                    ▼
        task_queue (Pg) ────────► Worker loop          Allocator
                                       │                    │
                                       └──┬─────────────────┘
                                          ▼
                              ┌──── Placement engine ─────┐
                              │   • model registry        │
                              │   • fleet state (live)    │
                              │   • priority + preempt    │
                              │   • configurable headroom │
                              └──────────┬────────────────┘
                                         ▼
                              ┌── Lifecycle manager ──┐
                              │ DISPATCH / WAKE /     │
                              │ SLEEP / START / STOP  │
                              └──────────┬────────────┘
                                         │ HTTP
                                         ▼
                              ┌── vllm-fleet-broker-agent
                              │   (on each node)
                              ▼
                              systemctl + vLLM admin
```

Producers (your ingestion service, chat workers, batch jobs) call:

- **`POST /tasks`** — for batch-ish work. Producer enqueues, worker loop processes, producer long-polls for the result. Survives restarts.
- **`POST /allocate`** — for interactive callers. Returns a vLLM endpoint URL + a lease; caller streams directly. Releases via `POST /release/{lease_id}` or auto-expiry.

See [`broker/ARCHITECTURE.md`](broker/ARCHITECTURE.md) for the full design and [`broker/HOW_TO_USE.md`](broker/HOW_TO_USE.md) for client examples.

## Quick start

### 1. On each node, install the agent

```bash
cd node-agent
sudo ./install.sh           # creates the systemd unit + sudoers entry
systemctl status vllm-fleet-broker-agent
```

The agent listens on `:18791` and exposes a uniform HTTP surface for the broker
to drive `systemctl` and vLLM's `/wake_up` / `/sleep` admin endpoints. See
[`node-agent/README.md`](node-agent/README.md).

### 2. On the control plane, configure and run the broker

```bash
cd broker
cp config/models.example.yaml    config/models.yaml
cp config/nodes.example.yaml     config/nodes.yaml
cp config/priorities.example.yaml config/priorities.yaml
# edit each to match your fleet

pip install -r requirements.txt
DATABASE_URL=postgres://... uvicorn app.main:app --host 0.0.0.0 --port 18792
```

Or via Docker — see `broker/Dockerfile`.

### 3. Submit work

```python
import httpx
async with httpx.AsyncClient() as c:
    r = await c.post("http://broker:18792/tasks", json={
        "task_type":   "summarise_call",
        "model_class": "summarization",
        "priority":    5,
        "payload":     {"messages": [...], "max_tokens": 512},
    })
    task_id = r.json()["task_id"]
    # then GET /tasks/{task_id}/wait
```

## Why it exists

Running multi-node vLLM serving in production hits a fistful of problems vLLM
itself doesn't solve:

- **VRAM bin-packing across heterogeneous models** with safe headroom and
  preemption when a higher-priority request arrives.
- **Model lifecycle** — vLLM's sleep/wake admin endpoints exist but nothing
  orchestrates them with retries and atomic state transitions.
- **A single front door** so callers don't each have to know which node hosts
  which model.
- **Cloud overflow** as a controlled escape hatch with hard daily caps, not a
  silent default.

vllm-fleet-broker is the layer that makes this boring.

## Status & limits

- Single-region. No cross-cluster scheduling.
- One broker instance (single source of truth for fleet state). HA is out of
  scope for v1.
- vLLM-specific — the lifecycle adapter uses vLLM's admin endpoints. Adapters
  for other backends are doable but not shipped.

## Contributing

PRs welcome. Before committing:

```bash
./scripts/precommit-scrub.sh
```

— a four-lens audit (host paths, API-key shapes, calendar dates, non-allowlisted
URLs) plus an optional `--extra <file>` for private name lists kept outside
the repo. Wirable as a git pre-commit hook (see the script header).

## License

Apache 2.0. See [LICENSE](LICENSE).
