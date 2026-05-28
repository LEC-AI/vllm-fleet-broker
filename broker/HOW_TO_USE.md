# How to use vllm-fleet-broker

You're a producer of LLM work. Pick the pattern that fits.

## Pattern A — batch task (recordings, ingestion, async work)

```python
import httpx, asyncio

RM = "http://vllm-fleet-broker:18792"

async def run_extraction(messages: list[dict], priority: int = 7) -> str:
    """Submit and wait for completion. Used by your producer (e.g. ingestion or chat worker)."""
    async with httpx.AsyncClient(timeout=30) as c:
        r = await c.post(f"{RM}/tasks", json={
            "task_type":   "my_task_name",     # descriptive, free-form
            "model_class": "extraction",       # must be a class declared in models.yaml
            "priority":    priority,           # 1=highest, 10=lowest
            "payload": {
                "messages":    messages,
                "max_tokens":  1024,
                "temperature": 0.2,
            },
            "max_retries": 3,
        })
        r.raise_for_status()
        task_id = r.json()["task_id"]

    # Long-poll for the result. The /wait endpoint blocks server-side.
    async with httpx.AsyncClient(timeout=620) as c:
        r = await c.post(f"{RM}/tasks/{task_id}/wait", params={
            "timeout_s": 600,  # server will return 408 after this
            "poll_s": 1.0,
        })
    row = r.json()
    if row["status"] != "done":
        raise RuntimeError(f"task {task_id} {row['status']}: {row.get('error_msg')}")
    return row["result"]["choices"][0]["message"]["content"]
```

What happens behind the scenes:

1. Task lands in `task_queue` with status `queued`.
2. Worker loop claims it (`SELECT FOR UPDATE SKIP LOCKED`).
3. Placement engine picks a model+node. If GPU memory is tight, it may:
   * wait briefly for the system to settle, or
   * evict a sleeping model to free VRAM, or
   * preempt an awake lower-priority model.
4. Lifecycle manager wakes/loads the model if not already running.
5. Dispatcher makes the actual chat-completions call.
6. Result written back to `task_queue.result`.
7. Your `/wait` returns.

If anything transient fails, the task is retried up to `max_retries` (3 by
default).

## Pattern B — synchronous allocation (chat agents, real-time)

```python
import httpx

RM = "http://vllm-fleet-broker:18792"

async def chat_with_local_model(messages: list[dict], session_id: str) -> dict:
    # 1. Reserve a model slot.
    async with httpx.AsyncClient(timeout=120) as c:
        r = await c.post(f"{RM}/allocate", json={
            "model_class":   "chat",      # or "deep_reasoning" etc.
            "priority":      2,           # interactive
            "session_id":    session_id,  # keeps model warm across turns
            "lease_ttl_s":   1800,        # 30 min
            "wait_timeout_s": 60.0,
        })
        if r.status_code == 503:
            raise RuntimeError(f"no capacity: {r.text}")
        r.raise_for_status()
        lease = r.json()

    # 2. Use the model directly — full OpenAI-compatible API including streaming.
    try:
        async with httpx.AsyncClient(timeout=300) as c:
            r = await c.post(lease["endpoint"], json={
                "model":     lease["model_id"],  # see /fleet for the model's vLLM name
                "messages":  messages,
                "max_tokens": 512,
            })
        return r.json()
    finally:
        # 3. Release so the model becomes eligible for idle sleep again.
        async with httpx.AsyncClient(timeout=10) as c:
            await c.post(f"{RM}/release/{lease['lease_id']}")
```

The lease auto-expires after `lease_ttl_s` if you forget to release. The
watchdog sweeps every 30s.

## Choosing priority

| You are… | Priority |
|---|---|
| an interactive chat (a user is waiting) | 1 |
| a chat sub-agent triggered from the orchestrator | 3 |
| a recording / call analysis pipeline | 7 |
| a document ingestion job | 8 |
| a backfill / batch job | 9 |

Lower-priority work can sit in the queue indefinitely without blocking
higher-priority work, because the worker filters by `eligible_classes`
and orders by priority.

## Choosing `model_class`

Look in `config/models.yaml`. Each model declares which classes it
serves. Phase 1 has one model (`extract`) serving:

```
extraction, summarization, entities, contextual_prefix, recording_analyze
```

When `chat-lg` is added (Phase 2), it'll serve `chat`, `deep_reasoning`,
`agent_research`.

If you ask for an unknown class, you get `400` immediately — the producer
won't sit in the queue with a bad request.

## Cloud fallback

By default, **off**. If you set `EMERGENCY_CLOUD_FALLBACK=1` on the
resource-manager and provide an `OPENROUTER_API_KEY`, then on any *transient*
local failure (connect refused, 5xx, timeout) the manager will try cloud
OpenRouter Haiku 4.5, subject to the daily caps:

* `CLOUD_FALLBACK_DAILY_USD_CAP` (default $5)
* `CLOUD_FALLBACK_DAILY_CALLS_CAP` (default 100)

Caps reset at UTC midnight. Both are tracked in Redis (fast) and Postgres
(durable audit in `cloud_fallback_spend`).

## Inspecting state

```bash
# Overall health
curl -s http://localhost:18792/health | jq

# Live fleet — per-node free VRAM and per-model state
curl -s http://localhost:18792/fleet | jq

# Queue snapshot
curl -s http://localhost:18792/queue/stats | jq

# Active leases (direct allocations)
curl -s http://localhost:18792/leases | jq

# A specific task
curl -s http://localhost:18792/tasks/<task_id> | jq
```
