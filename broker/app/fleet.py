"""In-memory state of the model fleet across all nodes.

Held by a single Fleet object owned by the worker loop. Updated by the
UtilizationWatcher (which polls node-agents) and the LifecycleManager
(which mutates state when it wakes / sleeps / starts / stops services).

Read by the PlacementEngine to make placement decisions.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .config import ModelSpec, NodeSpec, Registry

log = logging.getLogger("vllm_fleet_broker.fleet")


class ModelState(str, Enum):
    COLD     = "cold"      # systemd unit not running
    WARMING  = "warming"   # systemd start in progress
    AWAKE    = "awake"     # serving requests
    SLEEPING = "sleeping"  # vLLM /sleep — keeps ~2 GB GPU, instant wake


@dataclass
class ModelOnNode:
    """One model's state on one node."""
    model_id: str
    node_id: str
    state: ModelState = ModelState.COLD
    # Last time we observed activity (request dispatched, wake, etc.).
    # Used by the sleep/evict timers.
    last_used_at: float = field(default_factory=time.time)
    # When the most recent state transition started — for stuck-WARMING watchdog.
    state_changed_at: float = field(default_factory=time.time)
    # In-flight request count for this (model, node). Don't sleep while > 0.
    in_flight: int = 0
    # Last known VRAM usage on the node attributed to this model. Reset on sleep.
    estimated_vram_gb: float = 0.0

    def transition(self, new_state: ModelState) -> None:
        if self.state != new_state:
            log.info("[fleet] %s@%s: %s → %s", self.model_id, self.node_id, self.state.value, new_state.value)
            self.state = new_state
            self.state_changed_at = time.time()


@dataclass
class NodeStatus:
    """Live per-node telemetry, refreshed by the UtilizationWatcher."""
    node_id: str
    healthy: bool = False
    total_mib: int = 0
    used_mib: int = 0
    free_mib: int = 0
    gpu_util_pct: int = 0
    mem_util_pct: int = 0
    last_polled_at: float = 0.0

    @property
    def free_gb(self) -> float:
        return self.free_mib / 1024


@dataclass
class RegisteredService:
    """A GPU-using service that RM accounts for and (optionally) can preempt.

    These are self-reporting consumers (heartbeating to /registry/heartbeat)
    like any producer (ingestion, chat workers, recording analysers, etc.)
    from sibling repos. The placement engine:
      1. Subtracts their declared VRAM from the per-node budget so it won't
         try to load on top of them.
      2. If control_url is set AND their owner_priority is at least
         PREEMPT_GAP higher (numerically) than an incoming request, RM
         POSTs {control_url}/sleep to reclaim their VRAM for the request.
         Services with no control_url are accounting-only — RM cannot
         reclaim their VRAM (good for chat-critical services like embed).
    """
    service_id: str
    node_id: str
    vram_gb: float
    in_flight: int = 0
    tags: tuple[str, ...] = ()
    last_seen: float = field(default_factory=time.time)
    ttl_s: float = 45.0
    source: str = "heartbeat"  # "heartbeat" | "nodes_yaml_static"
    # Numeric priority of work this service performs. RM may preempt this
    # service only if owner_priority >= incoming_priority + PREEMPT_GAP.
    # Default 5 leaves it preemptable for chat (1-2) but not for routine work.
    owner_priority: int = 5
    # Base URL where RM can POST /sleep + /wake_up + GET /is_sleeping.
    # If None, RM tracks the service but cannot preempt it.
    control_url: Optional[str] = None

    @property
    def expires_at(self) -> float:
        return self.last_seen + self.ttl_s

    def is_expired(self, *, now: Optional[float] = None) -> bool:
        return (now or time.time()) > self.expires_at

    @property
    def is_preemptable(self) -> bool:
        """True if RM has a way to reclaim this service's VRAM."""
        return bool(self.control_url) and self.vram_gb > 0.5


class Fleet:
    """Authoritative fleet state. All mutations go through this object."""

    def __init__(self, registry: Registry):
        self.registry = registry
        # (model_id, node_id) → ModelOnNode
        self._models: dict[tuple[str, str], ModelOnNode] = {}
        # node_id → NodeStatus
        self._nodes: dict[str, NodeStatus] = {
            n.id: NodeStatus(node_id=n.id) for n in registry.nodes
        }
        # service_id → RegisteredService (services we account for but don't lifecycle)
        self._registered: dict[str, RegisteredService] = {}
        # Single lock — fleet state changes are infrequent and we want them
        # ordered. The async functions in lifecycle.py acquire this around
        # any state mutation.
        self.lock = asyncio.Lock()

    # ── Snapshots ───────────────────────────────────────────────

    def node_status(self, node_id: str) -> NodeStatus:
        return self._nodes[node_id]

    def all_node_status(self) -> list[NodeStatus]:
        return list(self._nodes.values())

    def model_status(self, model_id: str, node_id: str) -> ModelOnNode:
        key = (model_id, node_id)
        if key not in self._models:
            self._models[key] = ModelOnNode(model_id=model_id, node_id=node_id)
        return self._models[key]

    def awake_models_on(self, node_id: str) -> list[ModelOnNode]:
        return [m for m in self._models.values() if m.node_id == node_id and m.state == ModelState.AWAKE]

    def sleeping_models_on(self, node_id: str) -> list[ModelOnNode]:
        return [m for m in self._models.values() if m.node_id == node_id and m.state == ModelState.SLEEPING]

    def all_models(self) -> list[ModelOnNode]:
        """All (model, node) entries in any state. Snapshot — caller iterates safely."""
        return list(self._models.values())

    def occupancy_on(self, node_id: str) -> float:
        """Sum of estimated VRAM held by AWAKE models on this node, in GB.

        Sleeping models hold a ~2 GB floor each but we ignore that — it's
        included in the safe_vram_gb buffer.
        """
        return sum(
            m.estimated_vram_gb
            for m in self._models.values()
            if m.node_id == node_id and m.state == ModelState.AWAKE
        )

    def find_awake(self, model_id: str) -> Optional[ModelOnNode]:
        for m in self._models.values():
            if m.model_id == model_id and m.state == ModelState.AWAKE:
                return m
        return None

    def find_sleeping(self, model_id: str) -> list[ModelOnNode]:
        return [m for m in self._models.values()
                if m.model_id == model_id and m.state == ModelState.SLEEPING]

    # ── Telemetry mutation (called by UtilizationWatcher) ────────

    def update_node_telemetry(
        self,
        node_id: str,
        *,
        healthy: bool,
        devices: Optional[list[dict]] = None,
    ) -> None:
        s = self._nodes[node_id]
        s.healthy = healthy
        s.last_polled_at = time.time()
        if devices:
            # Spark has one GPU per node, but be tolerant.
            total = sum(d.get("total_mib", 0) for d in devices)
            used  = sum(d.get("used_mib",  0) for d in devices)
            free  = sum(d.get("free_mib",  0) for d in devices)
            gpu_util = max((d.get("gpu_util_pct", 0) for d in devices), default=0)
            mem_util = max((d.get("mem_util_pct", 0) for d in devices), default=0)
            s.total_mib = total
            s.used_mib  = used
            s.free_mib  = free
            s.gpu_util_pct = gpu_util
            s.mem_util_pct = mem_util

    # ── Activity tracking ───────────────────────────────────────

    def touch(self, model_id: str, node_id: str) -> None:
        m = self.model_status(model_id, node_id)
        m.last_used_at = time.time()

    def inc_in_flight(self, model_id: str, node_id: str) -> None:
        self.model_status(model_id, node_id).in_flight += 1

    def dec_in_flight(self, model_id: str, node_id: str) -> None:
        m = self.model_status(model_id, node_id)
        m.in_flight = max(0, m.in_flight - 1)

    # ── Registered (heartbeat) services ─────────────────────────

    def upsert_registered(
        self,
        *,
        service_id: str,
        node_id: str,
        vram_gb: float,
        in_flight: int = 0,
        tags: Optional[list[str]] = None,
        ttl_s: float = 45.0,
        source: str = "heartbeat",
        owner_priority: int = 5,
        control_url: Optional[str] = None,
    ) -> RegisteredService:
        """Add or refresh a registered service.

        Heartbeats are idempotent — same service_id + node_id arriving twice
        just refreshes last_seen. Changing node_id moves the service.
        """
        svc = RegisteredService(
            service_id=service_id,
            node_id=node_id,
            vram_gb=float(vram_gb),
            in_flight=int(in_flight),
            tags=tuple(tags or ()),
            last_seen=time.time(),
            ttl_s=float(ttl_s),
            source=source,
            owner_priority=int(owner_priority),
            control_url=control_url,
        )
        prev = self._registered.get(service_id)
        self._registered[service_id] = svc
        if prev is None:
            log.info(
                "[fleet] registered service %s on %s holding %.1f GB (pri=%d, %s)",
                service_id, node_id, vram_gb, owner_priority,
                "preemptable" if svc.is_preemptable else "accounting-only",
            )
        elif prev.node_id != node_id or abs(prev.vram_gb - vram_gb) > 0.5:
            log.info(
                "[fleet] registered service %s changed: %s/%.1fGB → %s/%.1fGB",
                service_id, prev.node_id, prev.vram_gb, node_id, vram_gb,
            )
        return svc

    def remove_registered(self, service_id: str) -> bool:
        return self._registered.pop(service_id, None) is not None

    def purge_expired_registrations(self) -> list[RegisteredService]:
        """Drop any registered service whose heartbeat TTL has lapsed.

        Returns the dropped entries so the caller can log them. Static
        entries (source="nodes_yaml_static") never expire — they refresh
        themselves via the loader.
        """
        now = time.time()
        dropped: list[RegisteredService] = []
        for sid, svc in list(self._registered.items()):
            if svc.source == "nodes_yaml_static":
                continue
            if svc.is_expired(now=now):
                dropped.append(svc)
                del self._registered[sid]
        for svc in dropped:
            log.warning(
                "[fleet] registered service %s on %s expired (held %.1f GB)",
                svc.service_id, svc.node_id, svc.vram_gb,
            )
        return dropped

    def all_registered(self) -> list[RegisteredService]:
        return list(self._registered.values())

    def registered_on(self, node_id: str) -> list[RegisteredService]:
        return [s for s in self._registered.values() if s.node_id == node_id]

    def registered_vram_on(self, node_id: str) -> float:
        """Sum of VRAM (GB) held by registered services on this node."""
        return sum(s.vram_gb for s in self._registered.values() if s.node_id == node_id)

    def mark_registered_slept(self, service_id: str, *, sleeping_vram_gb: float = 0.5) -> None:
        """Update our local view immediately after we POST /sleep so the
        next placement decision sees the freed budget without waiting on
        the next heartbeat. The service's next heartbeat will overwrite
        this with its real declared value."""
        svc = self._registered.get(service_id)
        if svc is None:
            return
        svc.vram_gb = float(sleeping_vram_gb)
        svc.last_seen = time.time()
