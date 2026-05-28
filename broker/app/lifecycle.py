"""Lifecycle manager — execute placement actions through node-agents.

Wraps wake / sleep / start / stop with retries, atomic fleet-state
transitions, and idempotent semantics. Single source of truth for any
model-on-node state change.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

from .config import ModelSpec, NodeSpec, Registry, Settings
from .fleet import Fleet, ModelState
from .node_agent_client import NodeAgentClient, NodeAgentError
from .placement import Placement, PlacementAction

log = logging.getLogger("vllm_fleet_broker.lifecycle")


class LifecycleError(RuntimeError):
    pass


class LifecycleManager:
    """Owns wake/sleep/start/stop. All paths go through here."""

    def __init__(self, registry: Registry, fleet: Fleet, settings: Settings):
        self.registry = registry
        self.fleet = fleet
        self.settings = settings
        # One client per node, reused across calls.
        self._clients: dict[str, NodeAgentClient] = {
            n.id: NodeAgentClient(n, timeout_s=settings.node_agent_timeout_s)
            for n in registry.nodes
        }

    def client(self, node_id: str) -> NodeAgentClient:
        return self._clients[node_id]

    # ── Public actions ──────────────────────────────────────────

    async def apply(self, placement: Placement) -> None:
        """Apply a Placement decision so that the chosen model is AWAKE on
        the chosen node(s) by the time this returns."""
        if placement.action == PlacementAction.DEFER:
            raise LifecycleError(f"cannot apply DEFER placement: {placement.reason}")

        assert placement.model is not None
        nodes = placement.nodes or ([placement.node] if placement.node else [])
        if not nodes:
            raise LifecycleError("placement has no target nodes")

        async with self.fleet.lock:
            if placement.action == PlacementAction.DISPATCH:
                for n in nodes:
                    self.fleet.touch(placement.model.id, n.id)
                from . import placement as _p
                _p.record_owner_priority(placement.model.id, nodes[0].id, placement.priority)
                return

            if placement.action == PlacementAction.PREEMPT_AND_GO:
                # Put awake lower-priority models to sleep first.
                for model_id, node_id in (placement.preempt or []):
                    log.info("[lifecycle] preempting %s@%s (lower priority)", model_id, node_id)
                    await self._sleep_model_unlocked(model_id, node_id)
                # And tell preemptable registered services to release their VRAM.
                for service_id, control_url, vram_gb in (placement.preempt_registered or []):
                    log.info("[lifecycle] sleeping registered %s @ %s (~%.1fGB) for placement",
                             service_id, control_url, vram_gb)
                    await self._sleep_registered_unlocked(service_id, control_url)

            if placement.action == PlacementAction.EVICT_AND_GO:
                for model_id, node_id in (placement.evict or []):
                    await self._stop_model(model_id, node_id)
                # Fall through to cold-load / wake of target.

            # Multi-node (TP>1) handling: vLLM's tensor-parallel deployment
            # only starts ONE vllm serve process — on the head node (nodes[0]).
            # The other nodes contribute their GPUs via a pre-existing Ray
            # cluster (ray-head.service on the head, ray-worker.service on
            # workers). Starting `vllm-{model}.service` on a worker node is
            # wrong: it would try to bring up a second vllm head and fail.
            #
            # So: cold_load / wake the systemd unit only on the head node.
            # For accounting, mark the worker nodes as AWAKE with their
            # per-rank VRAM share so the placement engine doesn't try to
            # schedule another model on top of those shards.
            head = nodes[0]
            workers = nodes[1:]

            if placement.action == PlacementAction.WAKE:
                await self._wake_on(placement.model, head)
            else:
                # COLD_LOAD, EVICT_AND_GO, PREEMPT_AND_GO all fall through.
                await self._cold_load_on(placement.model, head)

            # Reserve VRAM on worker nodes for the TP shards they're hosting.
            if workers:
                per_rank_gb = placement.model.estimated_vram_gb / max(1, len(nodes))
                for n in workers:
                    mon = self.fleet.model_status(placement.model.id, n.id)
                    mon.estimated_vram_gb = per_rank_gb
                    mon.transition(ModelState.AWAKE)
                    self.fleet.touch(placement.model.id, n.id)
                log.info("[lifecycle] reserved %.0fGB per worker on %s for TP>1 of %s",
                         per_rank_gb, [n.id for n in workers], placement.model.id)

            # Record who this placement was for so future preemption decisions
            # know not to evict it for an equal-or-lower-priority caller.
            from . import placement as _p
            _p.record_owner_priority(placement.model.id, head.id, placement.priority)

    async def sleep_model(self, model_id: str, node_id: str) -> None:
        """Idle sleep — vLLM /sleep level 2 (full unload, fast wake)."""
        async with self.fleet.lock:
            await self._sleep_model_unlocked(model_id, node_id)

    async def _sleep_model_unlocked(self, model_id: str, node_id: str) -> None:
        """Sleep implementation. Caller must hold fleet.lock."""
        spec = self.registry.model_by_id(model_id)
        if spec is None:
            log.warning("[sleep] unknown model %s", model_id)
            return
        mon = self.fleet.model_status(model_id, node_id)
        if mon.state != ModelState.AWAKE:
            log.debug("[sleep] %s@%s not awake (state=%s), skip", model_id, node_id, mon.state.value)
            return
        if mon.in_flight > 0:
            log.debug("[sleep] %s@%s has %d in-flight, skip", model_id, node_id, mon.in_flight)
            return
        try:
            await self.client(node_id).sleep(spec.service_name, level=2)
            mon.transition(ModelState.SLEEPING)
            mon.estimated_vram_gb = 0.0
            log.info("[sleep] %s@%s slept (level 2)", model_id, node_id)
        except Exception as e:
            log.error("[sleep] %s@%s failed: %s", model_id, node_id, e)

    async def _sleep_registered_unlocked(self, service_id: str, control_url: str) -> None:
        """POST /sleep to a preemptable registered service. Best-effort —
        if it fails we log and move on (placement will see the unfreed
        budget on the next attempt). Caller must hold fleet.lock."""
        import httpx
        url = f"{control_url.rstrip('/')}/sleep"
        try:
            async with httpx.AsyncClient(timeout=30) as c:
                r = await c.post(url)
            if r.status_code >= 300:
                log.error("[lifecycle] sleep %s → %s %s",
                          service_id, r.status_code, r.text[:200])
                return
        except Exception as e:
            log.error("[lifecycle] sleep %s failed: %s", service_id, e)
            return
        # Optimistic local view — the next heartbeat overwrites this with
        # the service's real declared sleeping VRAM.
        self.fleet.mark_registered_slept(service_id)
        log.info("[lifecycle] %s slept (registered)", service_id)

    async def evict_model(self, model_id: str, node_id: str) -> None:
        """Stop the systemd unit completely — used when sleep idle expired or
        we need the GPU floor freed."""
        async with self.fleet.lock:
            await self._stop_model(model_id, node_id)

    # ── Internal primitives ─────────────────────────────────────

    async def _stop_model(self, model_id: str, node_id: str) -> None:
        """Caller holds fleet lock."""
        spec = self.registry.model_by_id(model_id)
        if spec is None:
            return
        mon = self.fleet.model_status(model_id, node_id)
        if mon.state == ModelState.COLD:
            return
        try:
            await self.client(node_id).stop(spec.service_name)
            mon.transition(ModelState.COLD)
            mon.estimated_vram_gb = 0.0
            log.info("[evict] %s@%s stopped", model_id, node_id)
        except Exception as e:
            log.error("[evict] %s@%s stop failed: %s", model_id, node_id, e)

    async def _cold_load_on(self, model: ModelSpec, node: NodeSpec) -> None:
        """Start the systemd unit and wait for vLLM to come up. Caller holds lock."""
        mon = self.fleet.model_status(model.id, node.id)
        if mon.state == ModelState.AWAKE:
            return
        mon.transition(ModelState.WARMING)

        try:
            await self.client(node.id).start(model.service_name)
        except Exception as e:
            mon.transition(ModelState.COLD)
            raise LifecycleError(f"start failed on {node.id}: {e}") from e

        # Poll for ready. vLLM exposes /v1/models when the API is up.
        ok = await self._wait_until_ready(model, node, deadline_s=900)
        if not ok:
            mon.transition(ModelState.COLD)
            # Best-effort stop so we don't leave a zombie.
            try:
                await self.client(node.id).stop(model.service_name)
            except Exception:
                pass
            raise LifecycleError(f"{model.id}@{node.id} did not become ready in time")

        mon.estimated_vram_gb = model.estimated_vram_gb
        mon.transition(ModelState.AWAKE)
        self.fleet.touch(model.id, node.id)
        log.info("[cold_load] %s@%s ready", model.id, node.id)

    async def _wake_on(self, model: ModelSpec, node: NodeSpec) -> None:
        """Wake a SLEEPING model. Caller holds lock."""
        mon = self.fleet.model_status(model.id, node.id)
        if mon.state == ModelState.AWAKE:
            return
        mon.transition(ModelState.WARMING)
        try:
            await self.client(node.id).wake(model.service_name)
        except Exception as e:
            mon.transition(ModelState.SLEEPING)  # likely still asleep
            raise LifecycleError(f"wake failed on {node.id}: {e}") from e

        # After wake, /v1/models should respond quickly.
        ok = await self._wait_until_ready(model, node, deadline_s=120)
        if not ok:
            mon.transition(ModelState.SLEEPING)
            raise LifecycleError(f"{model.id}@{node.id} not ready after wake")

        mon.estimated_vram_gb = model.estimated_vram_gb
        mon.transition(ModelState.AWAKE)
        self.fleet.touch(model.id, node.id)
        log.info("[wake] %s@%s ready", model.id, node.id)

    async def _wait_until_ready(
        self,
        model: ModelSpec,
        node: NodeSpec,
        *,
        deadline_s: int,
        poll_s: float = 2.0,
    ) -> bool:
        """Poll the node-agent for the model's vLLM /v1/models endpoint until
        it returns. Returns False on timeout."""
        import httpx
        url = f"http://{_node_host(node)}:{model.port}/v1/models"
        deadline = time.time() + deadline_s
        attempt = 0
        async with httpx.AsyncClient(timeout=10) as c:
            while time.time() < deadline:
                attempt += 1
                try:
                    r = await c.get(url)
                    if r.status_code == 200:
                        return True
                except Exception as e:
                    # Quiet: model is still warming up, that's expected.
                    if attempt % 30 == 0:
                        log.debug("[wait_ready] %s@%s still warming: %s", model.id, node.id, e)
                await asyncio.sleep(poll_s)
        return False


def _node_host(node: NodeSpec) -> str:
    """Extract the hostname from a node's agent_url for use as the vLLM host.

    The vLLM HTTP server listens on the same host the node-agent is on. We
    extract the host portion from agent_url (http://host:18791).
    """
    from urllib.parse import urlparse
    p = urlparse(node.agent_url)
    return p.hostname or "localhost"


def node_host(node: NodeSpec) -> str:
    """Public version of _node_host for the dispatcher."""
    return _node_host(node)
