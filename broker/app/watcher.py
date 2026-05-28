"""Utilization watcher — polls each node-agent for live GPU state and pushes
into Fleet so the PlacementEngine has fresh numbers to decide on.

Also performs service discovery: if a vllm-<model>.service is already
running on a node when the RM starts (e.g. because the RM was restarted
mid-session, or someone started it by hand), the watcher transitions the
fleet entry to AWAKE so placement doesn't try to cold-load it again.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Set

import httpx

from .config import Registry, Settings
from .fleet import Fleet, ModelState
from .node_agent_client import NodeAgentClient

log = logging.getLogger("vllm_fleet_broker.watcher")


class UtilizationWatcher:
    def __init__(self, registry: Registry, fleet: Fleet, settings: Settings):
        self.registry = registry
        self.fleet = fleet
        self.interval_s = settings.watcher_interval_s
        self._clients = {
            n.id: NodeAgentClient(n, timeout_s=10.0)
            for n in registry.nodes
        }
        # Track which (model_id, node_id) pairs we've already discovered as
        # awake — skips redundant /v1/models probes on subsequent ticks.
        self._discovered: Set[tuple] = set()

    async def run(self) -> None:
        log.info("watcher starting interval=%.1fs", self.interval_s)
        while True:
            try:
                await self._poll_once()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.error("watcher poll error: %s", e, exc_info=True)
            await asyncio.sleep(self.interval_s)

    async def _poll_once(self) -> None:
        await asyncio.gather(*(self._poll_node(node_id) for node_id in self._clients))

    async def _poll_node(self, node_id: str) -> None:
        client = self._clients[node_id]
        try:
            devices = await client.gpu()
        except Exception as e:
            log.warning("[%s] gpu poll failed: %s", node_id, e)
            self.fleet.update_node_telemetry(node_id, healthy=False, devices=None)
            return
        self.fleet.update_node_telemetry(node_id, healthy=True, devices=devices)

        # Service discovery: for each model that should run on this node,
        # if its systemd unit is active AND vLLM is responding /v1/models,
        # promote fleet state COLD → AWAKE. This handles the case where the
        # RM was restarted while services were already running.
        for model in self.registry.models:
            if model.allowed_nodes and node_id not in model.allowed_nodes:
                continue
            mon = self.fleet.model_status(model.id, node_id)
            if mon.state != ModelState.COLD:
                continue
            key = (model.id, node_id)
            if key in self._discovered:
                continue
            try:
                detail = await client.service_detail(model.service_name)
            except Exception:
                continue
            if detail.get("active") != "active":
                continue
            # Service unit running — probe vLLM to confirm model loaded.
            from .lifecycle import node_host
            url = f"http://{node_host(model_node_for_lookup(self.registry, node_id))}:{model.port}/v1/models"
            try:
                async with httpx.AsyncClient(timeout=5) as c:
                    r = await c.get(url)
                if r.status_code != 200:
                    continue
                # Confirm the served model matches what's registered.
                served = r.json().get("data", [])
                served_ids = {d.get("id") for d in served}
                if model.path not in served_ids:
                    continue
            except Exception:
                continue
            # Adopt as AWAKE in fleet.
            mon.estimated_vram_gb = model.estimated_vram_gb
            mon.transition(ModelState.AWAKE)
            self.fleet.touch(model.id, node_id)
            self._discovered.add(key)
            log.info("[watcher] discovered already-running %s@%s → fleet AWAKE",
                     model.id, node_id)


def model_node_for_lookup(registry: Registry, node_id: str):
    """Helper — finds the NodeSpec by id (needed because lifecycle.node_host
    takes a NodeSpec, not an id)."""
    for n in registry.nodes:
        if n.id == node_id:
            return n
    raise ValueError(f"node {node_id} not in registry")
