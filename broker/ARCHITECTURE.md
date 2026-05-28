# vllm-fleet-broker — Architecture

## Why this exists

Every component that wants to use GPU compute (listener, ingestion, chat
agents, future workers) must go through this service. It is the **single
gate** for GPU access. It owns:

1. Which model is loaded on which node, and in what state (cold / warming /
   awake / sleeping).
2. Decisions about where to place a new request — based on free VRAM, current
   load, and the requester's priority.
3. Lifecycle commands — start, stop, sleep, wake — via per-node agents.
4. The escape hatch to cloud OpenRouter — *off by default*, capped at $5/day
   plus 100 calls/day when enabled.

This service does **not** run inference itself. It is a scheduler.

## Two interfaces, one engine

The same placement / lifecycle code is reached from two entry points:

### A. Queued tasks (`POST /tasks`)
For batch-ish, latency-tolerant work — recordings, document ingestion, anything
that's happy waiting a few seconds for capacity. Producer enqueues, worker
loop processes, producer long-polls for the result. Survives crashes.

### B. Synchronous allocation (`POST /allocate`)
For interactive callers — chat agents, real-time tool use. Returns an HTTP
endpoint the caller streams directly from. Lease-based: holder is responsible
for `POST /release/{lease_id}` when done, else the lease auto-expires.

```
              ┌─ POST /tasks ──┐         ┌── POST /allocate ──┐
              ▼                ▼         ▼                    ▼
        task_queue (Pg) ────────► Worker loop          Allocator
                                       │                    │
                                       └──┬─────────────────┘
                                          │
                                          ▼
                              ┌──── Placement engine ─────┐
                              │   • model registry        │
                              │   • fleet state (live)    │
                              │   • priority + preempt    │
                              │   • 15% VRAM headroom     │
                              └──────────┬────────────────┘
                                         │
                                         ▼
                              ┌── Lifecycle manager ──┐
                              │ DISPATCH / WAKE /     │
                              │ COLD_LOAD / EVICT /   │
                              │ PREEMPT_AND_GO        │
                              └──────────┬────────────┘
                                         │ HTTP
                                         ▼
                          ┌── vllm-fleet-broker-agent on each node ──┐
                          │   systemctl, vLLM /sleep /wake_up  │
                          │   pynvml memory snapshots          │
                          └────────────────────────────────────┘
```

## Priority model

Numeric, 1 (highest) — 10 (lowest). Producers declare priority on every
request.

| Range | Use |
|---|---|
| 1-2 | Interactive chat from a real user, real-time tool use |
| 3-4 | Background chat agents (e.g. orchestrator delegating to a research agent) |
| 5 | Default (most tasks) |
| 6-7 | Recording analysis |
| 8 | Document ingestion, backfills |
| 9-10 | Maintenance / non-essential |

### Preemption rule

A request at priority *P* may preempt (sleep) an awake model owned by a
request at priority *≥ P + 2*. Same-priority requests do not preempt each
other — they wait. An awake model with `in_flight > 0` is never preempted
mid-call; we wait until the inference completes.

### Eviction rule

A sleeping model can be fully evicted (process stopped) to make room for any
incoming request, oldest-used first (LRU among sleeping models). Sleeping
models are not "owned" by a priority — they just hold a ~2 GB VRAM floor.

## Placement actions

| Action | Trigger | Cost |
|---|---|---|
| `DISPATCH` | model already AWAKE on a node | ~0 ms |
| `WAKE` | model SLEEPING on a node with capacity | 1-10 s |
| `COLD_LOAD` | empty slot on a node | 20 s – 5 min |
| `EVICT_AND_GO` | sleeping models in the way | sleep evict + cold load |
| `PREEMPT_AND_GO` | awake lower-priority models in the way | sleep them + (wake or cold) |
| `DEFER` | no path forward — requeue / retry | (retry next tick) |

## OOM-safety mechanisms

1. **15% headroom** on every placement. We never plan to use the last 15%
   of `safe_vram_gb` (which itself is total VRAM minus an OS/CUDA reserve).
2. **Live telemetry** — the watcher polls per-node `pynvml` every 5 s. The
   placement engine refuses to load if reality disagrees with the model
   registry's estimate.
3. **One in-flight load per node at a time** — `Fleet.lock` serialises state
   mutations.
4. **Sleep-aware**: sleeping models count as ~2 GB toward node occupancy,
   inside the safe budget. Phase 2 will replace that estimate with the real
   sleep-mode footprint.
5. **Stuck-WARMING watchdog** — a model that has been in WARMING > 20 min
   is force-stopped and marked COLD. The current task is requeued.
6. **Crash recovery** — on resource-manager startup, every task in `running`
   is reset to `queued` with `retry_count++`.

## State machine per model-on-node

```
        ╔═══════════╗
        ║   COLD    ║◄────────────────────────────┐
        ║ no proc   ║                              │
        ╚═════╤═════╝                              │
              │ start (systemctl)                  │
              ▼                                    │
        ╔═══════════╗                              │
        ║  WARMING  ║                              │
        ╚═════╤═════╝                              │
              │ /v1/models returns 200             │ evict_after_sleep_s
              ▼                                    │
        ╔═══════════╗     /sleep level=2     ╔═════════════╗
        ║   AWAKE   ║─────────────────────►  ║  SLEEPING   ║
        ║  serving  ║◄──────────────────────  ║  ~2 GB GPU  ║
        ╚═══════════╝     /wake_up           ╚═════════════╝
```

Timers from `models.yaml`:

* `sleep_after_idle_s` — last_used_at + this → AWAKE → SLEEPING
* `evict_after_sleep_s` — sleep transition time + this → SLEEPING → COLD

Session-aware models do not sleep while any task with `session_id` for them
is queued, running, or completed within the last 30 min.

## What you'll actually see in operations

* `GET /health` — pg up, list of registered models/nodes, cloud flag
* `GET /fleet` — per-node free VRAM, per-(model,node) state, in-flight counts
* `GET /queue/stats` — counts by status
* `GET /leases` — current direct allocations
* `POST /tasks` — enqueue (202)
* `POST /tasks/{id}/wait?timeout_s=120` — long-poll for completion
* `POST /allocate` — synchronous lease for chat-style clients
* `POST /release/{lease_id}` — give back a lease

## Files

```
app/
├── main.py              entry + background-task wiring
├── config.py            settings + YAML registry loader
├── db.py                task_queue Postgres repo
├── node_agent_client.py HTTP client for per-node agent
├── fleet.py             in-memory fleet state + locks
├── placement.py         PURE LOGIC: where & how to put a model
├── lifecycle.py         executes placement decisions
├── dispatcher.py        OpenAI-compat HTTP call to a placed model
├── allocator.py         /allocate fast-path + lease tracking
├── watcher.py           polls node-agents every 5 s
├── watchdog.py          sleeps idle models, kills stuck-WARMING, requeues stuck tasks
├── cloud_guard.py       capped manual cloud fallback (off by default)
├── worker.py            main task-claim loop
└── api.py               HTTP surface
```

The split between `placement.py` (pure logic) and `lifecycle.py` (HTTP I/O
side effects) is deliberate: placement decisions are unit-testable and the
side effects are localised in one place.
