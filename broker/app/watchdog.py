"""Watchdogs — recover from stuck states.

Runs continuously alongside the worker loop:
  • Tasks stuck in 'running' beyond stuck_task_timeout_s → reset to queued
  • Models stuck in 'warming' beyond a deadline → force-stop the systemd unit
  • Idle awake models past their sleep_after_idle_s → put to sleep
  • Idle sleeping models past their evict_after_sleep_s → stop the unit
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

import psycopg

from .config import Registry, Settings
from .db import expire_stuck_running, active_session_models
from .fleet import Fleet, ModelState
from .lifecycle import LifecycleManager

log = logging.getLogger("vllm_fleet_broker.watchdog")

# Force-stop if a model has been WARMING for this long (cold-load watchdog).
WARMING_DEADLINE_S = 1200  # 20 min


class Watchdog:
    def __init__(
        self,
        registry: Registry,
        fleet: Fleet,
        lifecycle: LifecycleManager,
        settings: Settings,
    ):
        self.registry = registry
        self.fleet = fleet
        self.lifecycle = lifecycle
        self.settings = settings
        self._pg: Optional[psycopg.AsyncConnection] = None

    def attach_pg(self, pg: psycopg.AsyncConnection) -> None:
        self._pg = pg

    async def run(self) -> None:
        log.info("watchdog starting interval=%.1fs stuck_after=%ds",
                 self.settings.watchdog_interval_s, self.settings.stuck_task_timeout_s)
        while True:
            try:
                await self._tick()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.error("watchdog tick error: %s", e, exc_info=True)
            await asyncio.sleep(self.settings.watchdog_interval_s)

    async def _tick(self) -> None:
        # 1. Stuck running tasks → requeue (or fail if max_retries reached).
        if self._pg is not None:
            try:
                n = await expire_stuck_running(self._pg, timeout_s=self.settings.stuck_task_timeout_s)
                if n:
                    log.warning("[watchdog] requeued %d stuck-running task(s)", n)
            except Exception as e:
                log.warning("[watchdog] expire_stuck_running failed: %s", e)

        # 2. Models stuck WARMING too long → stop.
        await self._sweep_warming()

        # 3. Sleep idle awake models.
        await self._sweep_idle_awake()

        # 4. Evict long-sleeping models.
        await self._sweep_idle_sleeping()

    async def _sweep_warming(self) -> None:
        now = time.time()
        for mon in self.fleet.all_models():
            if mon.state != ModelState.WARMING:
                continue
            age = now - mon.state_changed_at
            if age < WARMING_DEADLINE_S:
                continue
            log.warning("[watchdog] %s@%s stuck WARMING for %.0fs, force-stopping",
                        mon.model_id, mon.node_id, age)
            try:
                await self.lifecycle.evict_model(mon.model_id, mon.node_id)
            except Exception as e:
                log.error("[watchdog] force stop failed: %s", e)

    async def _sweep_idle_awake(self) -> None:
        # Determine session-protected models so we don't sleep them.
        protected: set[str] = set()
        if self._pg is not None:
            try:
                protected = await active_session_models(self._pg)
            except Exception:
                pass

        now = time.time()
        for mon in self.fleet.all_models():
            if mon.state != ModelState.AWAKE:
                continue
            if mon.in_flight > 0:
                continue
            spec = self.registry.model_by_id(mon.model_id)
            if spec is None:
                continue
            if spec.session_aware and mon.model_id in protected:
                continue
            # sleep_after_idle_s <= 0 means "never auto-sleep" (model stays warm).
            if spec.sleep_after_idle_s <= 0:
                continue
            idle = now - mon.last_used_at
            if idle < spec.sleep_after_idle_s:
                continue
            log.info("[watchdog] %s@%s idle %.0fs ≥ %ds → sleep",
                     mon.model_id, mon.node_id, idle, spec.sleep_after_idle_s)
            try:
                await self.lifecycle.sleep_model(mon.model_id, mon.node_id)
            except Exception as e:
                log.error("[watchdog] sleep failed: %s", e)

    async def _sweep_idle_sleeping(self) -> None:
        now = time.time()
        for mon in self.fleet.all_models():
            if mon.state != ModelState.SLEEPING:
                continue
            spec = self.registry.model_by_id(mon.model_id)
            if spec is None:
                continue
            # evict_after_sleep_s <= 0 means "never auto-evict from sleep".
            if spec.evict_after_sleep_s <= 0:
                continue
            idle = now - mon.state_changed_at  # how long sleeping
            if idle < spec.evict_after_sleep_s:
                continue
            log.info("[watchdog] %s@%s sleeping %.0fs ≥ %ds → evict",
                     mon.model_id, mon.node_id, idle, spec.evict_after_sleep_s)
            try:
                await self.lifecycle.evict_model(mon.model_id, mon.node_id)
            except Exception as e:
                log.error("[watchdog] evict failed: %s", e)
