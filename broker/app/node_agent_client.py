"""Async HTTP client for vllm-fleet-broker-agent."""

from __future__ import annotations

import logging
from typing import Any, Optional

import httpx

from .config import NodeSpec

log = logging.getLogger("vllm_fleet_broker.node_agent")


class NodeAgentError(RuntimeError):
    pass


class NodeAgentClient:
    """Thin async client around the per-node HTTP API.

    All methods are idempotent — wake/sleep/start/stop can be called safely
    on services already in the requested state.
    """

    def __init__(self, node: NodeSpec, *, timeout_s: float = 30.0):
        self.node = node
        self._timeout = timeout_s

    async def _get(self, path: str) -> Any:
        async with httpx.AsyncClient(timeout=self._timeout) as c:
            r = await c.get(f"{self.node.agent_url}{path}")
        if r.status_code != 200:
            raise NodeAgentError(f"{self.node.id} GET {path} → {r.status_code}: {r.text[:200]}")
        return r.json()

    async def _post(self, path: str, *, timeout_s: Optional[float] = None) -> Any:
        async with httpx.AsyncClient(timeout=timeout_s or self._timeout) as c:
            r = await c.post(f"{self.node.agent_url}{path}")
        if r.status_code >= 300:
            raise NodeAgentError(f"{self.node.id} POST {path} → {r.status_code}: {r.text[:200]}")
        return r.json() if r.content else {"ok": True}

    # ── Read ─────────────────────────────────────────────────────

    async def health(self) -> bool:
        try:
            await self._get("/health")
            return True
        except Exception as e:
            log.warning("[%s] health check failed: %s", self.node.id, e)
            return False

    async def gpu(self) -> list[dict[str, Any]]:
        """Returns list of devices on this node with total/used/free MiB."""
        data = await self._get("/gpu")
        return data.get("devices", [])

    async def list_services(self) -> list[dict[str, Any]]:
        data = await self._get("/services")
        return data.get("services", [])

    async def service_detail(self, name: str) -> dict[str, Any]:
        return await self._get(f"/services/{name}")

    # ── Lifecycle ────────────────────────────────────────────────

    async def start(self, name: str) -> None:
        await self._post(f"/services/{name}/start", timeout_s=180)

    async def stop(self, name: str) -> None:
        await self._post(f"/services/{name}/stop", timeout_s=120)

    async def restart(self, name: str) -> None:
        await self._post(f"/services/{name}/restart", timeout_s=180)

    async def wake(self, name: str) -> None:
        await self._post(f"/services/{name}/wake", timeout_s=180)

    async def sleep(self, name: str, level: int = 2) -> None:
        await self._post(f"/services/{name}/sleep?level={level}", timeout_s=60)

    async def is_sleeping(self, name: str) -> Optional[bool]:
        try:
            data = await self._get(f"/services/{name}/is_sleeping")
            return bool(data.get("is_sleeping"))
        except Exception as e:
            log.warning("[%s/%s] is_sleeping check failed: %s", self.node.id, name, e)
            return None
