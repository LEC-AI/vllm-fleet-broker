"""Synchronous /allocate fast-path.

For interactive callers (chat agents, real-time tool use) that don't want
to pay queue+poll latency. They ask the resource-manager for a model
allocation and receive back an HTTP endpoint they can stream from
directly.

Path order of operations:
  1. Caller POSTs /allocate {model_class, priority, …}
  2. Placement engine picks a model + node
  3. If model already AWAKE → return endpoint immediately (sub-second)
  4. If model SLEEPING → wake it (a few seconds)
  5. If model COLD → cold-load (tens of seconds; only for first call)
  6. Track an in-flight count so the watchdog won't sleep it under us
  7. Caller calls /release/{lease_id} when done

If the placement engine returns DEFER (full system, can't preempt),
return 503 immediately so caller can either retry or fall back gracefully.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Optional

from .config import Settings, Registry
from .fleet import Fleet
from .lifecycle import LifecycleManager, LifecycleError, node_host
from .placement import Placement, PlacementAction, PlacementEngine, record_owner_priority

log = logging.getLogger("vllm_fleet_broker.allocator")

# Default lease duration if caller doesn't supply one.
DEFAULT_LEASE_TTL_S = 600


@dataclass
class Lease:
    lease_id: str
    model_id: str
    node_id: str
    endpoint: str
    issued_at: float
    expires_at: float
    priority: int
    session_id: Optional[str]


class Allocator:
    def __init__(
        self,
        *,
        registry: Registry,
        fleet: Fleet,
        placement: PlacementEngine,
        lifecycle: LifecycleManager,
        settings: Settings,
    ):
        self.registry = registry
        self.fleet = fleet
        self.placement = placement
        self.lifecycle = lifecycle
        self.settings = settings
        self._leases: dict[str, Lease] = {}
        # Tracks (model_id, node_id) → lease_ids so we know in-flight counts
        # from synchronous allocs separately from worker-queue dispatches.
        self._holds: dict[tuple[str, str], set[str]] = {}
        self._lock = asyncio.Lock()

    async def allocate(
        self,
        *,
        model_class: str,
        priority: int = 5,
        session_id: Optional[str] = None,
        requested_model: Optional[str] = None,
        lease_ttl_s: int = DEFAULT_LEASE_TTL_S,
        wait_timeout_s: float = 90.0,
    ) -> Lease:
        """Pick (and if needed wake/load) a model and return a lease.

        Raises AllocationUnavailable if placement returns DEFER and the wait
        deadline elapses without capacity opening up.
        """
        deadline = time.time() + wait_timeout_s
        attempt = 0
        last_defer_reason = ""

        while time.time() < deadline:
            attempt += 1
            plan = self.placement.place(
                model_class=model_class,
                requested_model=requested_model,
                priority=priority,
            )
            if plan.action == PlacementAction.DEFER:
                last_defer_reason = plan.reason
                # Wait a tick for the system to free up (sleep timer might fire).
                await asyncio.sleep(0.5)
                continue

            try:
                await self.lifecycle.apply(plan)
            except LifecycleError as e:
                log.warning("[allocator] apply failed attempt=%d: %s", attempt, e)
                # Brief backoff then re-plan — fleet state may have changed.
                await asyncio.sleep(1.0)
                continue

            model = plan.model
            node = plan.node
            endpoint = f"http://{node_host(node)}:{model.port}/v1/chat/completions"

            lease = Lease(
                lease_id=str(uuid.uuid4()),
                model_id=model.id,
                node_id=node.id,
                endpoint=endpoint,
                issued_at=time.time(),
                expires_at=time.time() + lease_ttl_s,
                priority=priority,
                session_id=session_id,
            )
            await self._record_lease(lease)
            log.info("[allocator] lease=%s %s@%s endpoint=%s priority=%d ttl=%ds",
                     lease.lease_id, lease.model_id, lease.node_id, endpoint, priority, lease_ttl_s)
            return lease

        raise AllocationUnavailable(
            f"no capacity for model_class={model_class!r} priority={priority} "
            f"after {wait_timeout_s}s ({last_defer_reason or 'placement defer'})"
        )

    async def release(self, lease_id: str) -> bool:
        """Mark a lease released so the model becomes eligible for idle sleep.
        Returns True if the lease was found and released."""
        async with self._lock:
            lease = self._leases.pop(lease_id, None)
            if not lease:
                return False
            key = (lease.model_id, lease.node_id)
            self._holds.get(key, set()).discard(lease_id)
            if not self._holds.get(key):
                self._holds.pop(key, None)
            self.fleet.dec_in_flight(lease.model_id, lease.node_id)
            self.fleet.touch(lease.model_id, lease.node_id)
        log.info("[allocator] released lease=%s", lease_id)
        return True

    async def sweep_expired(self) -> int:
        """Watchdog hook — drop leases past their expiry so dead clients don't
        keep models pinned awake forever."""
        now = time.time()
        expired = [lid for lid, l in self._leases.items() if l.expires_at < now]
        for lid in expired:
            log.warning("[allocator] lease %s expired, force-releasing", lid)
            await self.release(lid)
        return len(expired)

    def lease_state(self) -> dict:
        return {
            lid: {
                "model_id": l.model_id,
                "node_id":  l.node_id,
                "priority": l.priority,
                "session_id": l.session_id,
                "issued_at": l.issued_at,
                "expires_at": l.expires_at,
            }
            for lid, l in self._leases.items()
        }

    # ── Internals ───────────────────────────────────────────────

    async def _record_lease(self, lease: Lease) -> None:
        async with self._lock:
            self._leases[lease.lease_id] = lease
            key = (lease.model_id, lease.node_id)
            self._holds.setdefault(key, set()).add(lease.lease_id)
            self.fleet.inc_in_flight(lease.model_id, lease.node_id)
            self.fleet.touch(lease.model_id, lease.node_id)
            record_owner_priority(lease.model_id, lease.node_id, lease.priority)


class AllocationUnavailable(RuntimeError):
    pass
