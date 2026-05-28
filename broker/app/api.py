"""HTTP API surface — task submission, status, fleet introspection,
and the synchronous /allocate fast-path for interactive callers.

NOTE: do NOT add `from __future__ import annotations` here — FastAPI's
body-detection breaks because pydantic models become forward refs and the
endpoint function thinks `req` is a query parameter.
"""

import asyncio
import logging
from typing import Any, Optional

import psycopg
from fastapi import APIRouter, Body, HTTPException, Query
from pydantic import BaseModel, Field

from . import db
from .allocator import Allocator, AllocationUnavailable
from .fleet import Fleet
from .config import PriorityPolicy, Registry, Settings

log = logging.getLogger("vllm_fleet_broker.api")


# ── Schemas (module-scope so FastAPI body-detection works) ───────


class EnqueueIn(BaseModel):
    task_type: str = Field(..., description="Caller-defined string, e.g. 'recording_analyze'")
    model_class: str = Field(..., description="One of the classes declared in models.yaml")
    payload: dict = Field(..., description="OpenAI chat-completions body (messages + options)")
    # Optional — when None, RM looks up the default for this task_type in
    # priorities.yaml (falling back to PriorityPolicy.default). Explicit
    # values always win.
    priority: Optional[int] = Field(None, ge=1, le=10,
                                    description="1=highest, 10=lowest. Omit to use the task_type default from priorities.yaml.")
    session_id: Optional[str] = None
    requested_model: Optional[str] = None
    max_retries: int = Field(3, ge=0, le=10)
    source_table: Optional[str] = None
    source_id: Optional[str] = None
    callback_url: Optional[str] = None


class EnqueueOut(BaseModel):
    task_id: str


class AllocateIn(BaseModel):
    model_class: str = Field(..., description="One of the classes in models.yaml")
    priority: int = Field(3, ge=1, le=10, description="1 = highest. Chat agents use 1-2.")
    session_id: Optional[str] = None
    requested_model: Optional[str] = None
    lease_ttl_s: int = Field(600, ge=10, le=7200, description="Auto-release after this many seconds")
    wait_timeout_s: float = Field(90.0, ge=1.0, le=900.0, description="Max wait if placement defers")


class AllocateOut(BaseModel):
    lease_id: str
    model_id: str
    node_id: str
    endpoint: str
    expires_at: float
    priority: int


class RegistryHeartbeatIn(BaseModel):
    service_id: str = Field(..., min_length=1, max_length=128,
                            description="Stable identifier — same value on every heartbeat.")
    node_id: str = Field(..., description="Which node this service is running on.")
    vram_gb: float = Field(..., ge=0.0, le=512.0,
                           description="VRAM the service is currently holding, in GB.")
    in_flight: int = Field(0, ge=0, description="Optional — number of inflight requests.")
    tags: list[str] = Field(default_factory=list,
                            description="Optional — observability tags (e.g. ['embedding','rerank']).")
    ttl_s: float = Field(45.0, ge=5.0, le=600.0,
                         description="How long this heartbeat is valid. RM drops the entry if no fresh heartbeat arrives within this window.")
    owner_priority: int = Field(5, ge=1, le=10,
                                description="Numeric priority (1=highest) of this service's work. RM may preempt the service if its owner_priority is at least 2 higher than an incoming request's priority. Set low (1-2) for chat-critical services like embed; higher (7-9) for background work like recording analysis or ingestion.")
    control_url: Optional[str] = Field(None,
                                       description="Base URL where RM can POST /sleep, /wake_up, GET /is_sleeping. If unset, RM tracks the service but cannot preempt it — accounting-only.")


class RegistryHeartbeatOut(BaseModel):
    ok: bool
    expires_at: float
    next_heartbeat_in_s: float


def make_router(
    *,
    settings: Settings,
    registry: Registry,
    fleet: Fleet,
    allocator: Allocator,
    priorities: PriorityPolicy,
    get_pg,  # async callable returning the cached connection
) -> APIRouter:
    r = APIRouter()

    # ── Health & introspection ───────────────────────────────────

    @r.get("/health")
    async def health() -> dict[str, Any]:
        # Sanity: pg is reachable.
        try:
            pg = await get_pg()
            await pg.execute("SELECT 1")
            pg_ok = True
        except Exception as e:
            pg_ok = False
            log.warning("[health] pg failed: %s", e)
        return {
            "status": "ok" if pg_ok else "degraded",
            "pg": pg_ok,
            "models": [m.id for m in registry.models],
            "nodes":  [n.id for n in registry.nodes],
            "cloud_fallback_enabled": settings.cloud_fallback_enabled,
        }

    @r.get("/fleet")
    async def fleet_state() -> dict[str, Any]:
        async with fleet.lock:
            nodes = []
            for s in fleet.all_node_status():
                node_spec = registry.node_by_id(s.node_id)
                managed_awake_gb = sum(
                    m.estimated_vram_gb for m in fleet.all_models()
                    if m.node_id == s.node_id and m.state.value == "awake"
                )
                registered_gb = fleet.registered_vram_on(s.node_id)
                accounted_gb = managed_awake_gb + registered_gb
                unaccounted_gb = max(0.0, s.used_mib / 1024 - accounted_gb)
                nodes.append({
                    "id": s.node_id,
                    "healthy": s.healthy,
                    "free_gb": round(s.free_mib / 1024, 1),
                    "used_gb": round(s.used_mib / 1024, 1),
                    "total_gb": round(s.total_mib / 1024, 1),
                    "safe_vram_gb": node_spec.safe_vram_gb if node_spec else None,
                    "managed_awake_gb": round(managed_awake_gb, 1),
                    "registered_gb": round(registered_gb, 1),
                    "unaccounted_gb": round(unaccounted_gb, 1),
                    "gpu_util_pct": s.gpu_util_pct,
                    "mem_util_pct": s.mem_util_pct,
                })
            return {
                "nodes": nodes,
                "models": [
                    {
                        "model_id": m.model_id,
                        "node_id": m.node_id,
                        "state": m.state.value,
                        "in_flight": m.in_flight,
                        "estimated_vram_gb": m.estimated_vram_gb,
                        "last_used_at": m.last_used_at,
                        "state_changed_at": m.state_changed_at,
                    }
                    for m in fleet.all_models()
                ],
                "registered": [
                    {
                        "service_id": s.service_id,
                        "node_id": s.node_id,
                        "vram_gb": s.vram_gb,
                        "in_flight": s.in_flight,
                        "tags": list(s.tags),
                        "last_seen": s.last_seen,
                        "expires_at": s.expires_at,
                        "source": s.source,
                        "owner_priority": s.owner_priority,
                        "control_url": s.control_url,
                        "preemptable": s.is_preemptable,
                    }
                    for s in fleet.all_registered()
                ],
            }

    @r.get("/queue/stats")
    async def queue_stats() -> dict[str, int]:
        pg = await get_pg()
        return await db.status_counts(pg)

    # ── Task submission / lookup ────────────────────────────────

    @r.post("/tasks", response_model=EnqueueOut, status_code=202)
    async def enqueue(req: EnqueueIn = Body(...)) -> EnqueueOut:
        pg = await get_pg()
        # Validate model_class against registry early — caller mistakes shouldn't sit in queue.
        classes = {c for m in registry.models for c in m.classes}
        if req.model_class not in classes:
            raise HTTPException(
                400,
                f"unknown model_class={req.model_class!r}, valid: {sorted(classes)}",
            )
        if req.requested_model and not registry.model_by_id(req.requested_model):
            raise HTTPException(400, f"unknown requested_model={req.requested_model!r}")
        if not isinstance(req.payload, dict) or "messages" not in req.payload:
            raise HTTPException(400, "payload must be a dict containing 'messages'")
        effective_priority = (
            req.priority if req.priority is not None
            else priorities.for_task_type(req.task_type)
        )
        tid = await db.enqueue(
            pg,
            task_type=req.task_type,
            model_class=req.model_class,
            payload=req.payload,
            priority=effective_priority,
            session_id=req.session_id,
            requested_model=req.requested_model,
            max_retries=req.max_retries,
            source_table=req.source_table,
            source_id=req.source_id,
            callback_url=req.callback_url,
        )
        log.info("[api] enqueued task=%s type=%s class=%s pri=%d%s",
                 tid, req.task_type, req.model_class, effective_priority,
                 "" if req.priority is not None else " (from priorities.yaml)")
        return EnqueueOut(task_id=tid)

    @r.get("/tasks/{task_id}")
    async def get_task(task_id: str) -> dict[str, Any]:
        pg = await get_pg()
        row = await db.get_task(pg, task_id)
        if row is None:
            raise HTTPException(404, "task not found")
        # JSON-safe conversion: psycopg dict_row gives us datetimes; FastAPI handles them.
        return row

    # ── Synchronous /allocate fast-path ─────────────────────────

    @r.post("/allocate", response_model=AllocateOut)
    async def allocate(req: AllocateIn = Body(...)) -> AllocateOut:
        """Reserve a model+node slot and get back the endpoint to call directly.

        Use this when you don't want queue overhead — chat agents, interactive
        tool use, low-latency requests. Call POST /release/{lease_id} when done.
        """
        classes = {c for m in registry.models for c in m.classes}
        if req.model_class not in classes:
            raise HTTPException(400, f"unknown model_class={req.model_class!r}, valid: {sorted(classes)}")
        if req.requested_model and not registry.model_by_id(req.requested_model):
            raise HTTPException(400, f"unknown requested_model={req.requested_model!r}")
        try:
            lease = await allocator.allocate(
                model_class=req.model_class,
                priority=req.priority,
                session_id=req.session_id,
                requested_model=req.requested_model,
                lease_ttl_s=req.lease_ttl_s,
                wait_timeout_s=req.wait_timeout_s,
            )
        except AllocationUnavailable as e:
            raise HTTPException(503, str(e))
        return AllocateOut(
            lease_id=lease.lease_id,
            model_id=lease.model_id,
            node_id=lease.node_id,
            endpoint=lease.endpoint,
            expires_at=lease.expires_at,
            priority=lease.priority,
        )

    @r.post("/release/{lease_id}")
    async def release(lease_id: str) -> dict[str, Any]:
        ok = await allocator.release(lease_id)
        if not ok:
            raise HTTPException(404, "lease not found")
        return {"released": True, "lease_id": lease_id}

    @r.get("/leases")
    async def list_leases() -> dict[str, Any]:
        return {"leases": allocator.lease_state()}

    # ── Task wait endpoint ──────────────────────────────────────

    # ── Registered services (GPU broker accounting) ────────────

    @r.post("/registry/heartbeat", response_model=RegistryHeartbeatOut)
    async def registry_heartbeat(req: RegistryHeartbeatIn = Body(...)) -> RegistryHeartbeatOut:
        """Self-register / refresh a GPU-using service that RM doesn't lifecycle.

        Producers (any producer (ingestion, chat workers, agent runners)) call
        this every ttl_s/3 seconds (e.g. every 15s for the default 45s TTL).
        On gap, RM drops them from accounting and the freed VRAM becomes
        available for placement decisions.
        """
        node_ids = {n.id for n in registry.nodes}
        if req.node_id not in node_ids:
            raise HTTPException(400, f"unknown node_id={req.node_id!r}, valid: {sorted(node_ids)}")
        async with fleet.lock:
            svc = fleet.upsert_registered(
                service_id=req.service_id,
                node_id=req.node_id,
                vram_gb=req.vram_gb,
                in_flight=req.in_flight,
                tags=req.tags,
                ttl_s=req.ttl_s,
                source="heartbeat",
                owner_priority=req.owner_priority,
                control_url=req.control_url,
            )
        return RegistryHeartbeatOut(
            ok=True,
            expires_at=svc.expires_at,
            next_heartbeat_in_s=max(5.0, req.ttl_s / 3),
        )

    @r.delete("/registry/{service_id}")
    async def registry_deregister(service_id: str) -> dict[str, Any]:
        """Explicit deregister — e.g. service is shutting down cleanly."""
        async with fleet.lock:
            removed = fleet.remove_registered(service_id)
        if not removed:
            raise HTTPException(404, f"no registered service with id={service_id!r}")
        return {"deregistered": True, "service_id": service_id}

    @r.get("/registry")
    async def registry_list() -> dict[str, Any]:
        async with fleet.lock:
            return {
                "services": [
                    {
                        "service_id": s.service_id,
                        "node_id": s.node_id,
                        "vram_gb": s.vram_gb,
                        "in_flight": s.in_flight,
                        "tags": list(s.tags),
                        "last_seen": s.last_seen,
                        "expires_at": s.expires_at,
                        "ttl_s": s.ttl_s,
                        "source": s.source,
                        "owner_priority": s.owner_priority,
                        "control_url": s.control_url,
                        "preemptable": s.is_preemptable,
                    }
                    for s in fleet.all_registered()
                ],
            }

    @r.post("/tasks/{task_id}/wait")
    async def wait_for_task(
        task_id: str,
        timeout_s: float = Query(120.0, ge=1.0, le=900.0),
        poll_s: float = Query(1.0, ge=0.1, le=10.0),
    ) -> dict[str, Any]:
        """Long-poll until the task reaches a terminal state or timeout.

        Convenience endpoint for producers (listener, ingestion) that want to
        block on completion rather than implement polling themselves.
        """
        pg = await get_pg()
        deadline = asyncio.get_event_loop().time() + timeout_s
        while True:
            row = await db.get_task(pg, task_id)
            if row is None:
                raise HTTPException(404, "task not found")
            if row["status"] in ("done", "failed", "cancelled"):
                return row
            if asyncio.get_event_loop().time() >= deadline:
                raise HTTPException(408, f"task {task_id} not finished after {timeout_s}s (status={row['status']})")
            await asyncio.sleep(poll_s)

    return r
