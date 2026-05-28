"""Main worker loop — polls task_queue, places models, dispatches calls,
records results.

Single instance, single-task-at-a-time for Phase 1. Concurrency knobs
(parallel tasks per model, parallel models) are stubbed in for Phase 2.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

import httpx
import psycopg

from . import db
from .cloud_guard import CloudGuard, CloudUnavailable
from .config import Registry, Settings
from .dispatcher import Dispatcher, DispatchError, TransientDispatchError
from .fleet import Fleet
from .lifecycle import LifecycleError, LifecycleManager
from .placement import PlacementAction, PlacementEngine

log = logging.getLogger("vllm_fleet_broker.worker")


class Worker:
    def __init__(
        self,
        *,
        settings: Settings,
        registry: Registry,
        fleet: Fleet,
        placement: PlacementEngine,
        lifecycle: LifecycleManager,
        dispatcher: Dispatcher,
        cloud: CloudGuard,
    ):
        self.s = settings
        self.registry = registry
        self.fleet = fleet
        self.placement = placement
        self.lifecycle = lifecycle
        self.dispatcher = dispatcher
        self.cloud = cloud
        self._pg: Optional[psycopg.AsyncConnection] = None

    def attach_pg(self, pg: psycopg.AsyncConnection) -> None:
        self._pg = pg

    async def run(self) -> None:
        log.info("worker starting poll_interval=%.1fs", self.s.worker_poll_interval_s)
        if self._pg is None:
            raise RuntimeError("attach_pg() before run()")

        while True:
            try:
                ran = await self._claim_and_dispatch()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.error("worker loop error: %s", e, exc_info=True)
                ran = False
            # Idle backoff: if nothing to do, wait the poll interval. If we
            # ran something, loop immediately to drain a queue burst.
            if not ran:
                await asyncio.sleep(self.s.worker_poll_interval_s)

    async def _claim_and_dispatch(self) -> bool:
        eligible = self.placement.eligible_classes()
        task = await db.claim_next(self._pg, eligible_classes=eligible)
        if task is None:
            return False
        log.info("[worker] claimed task=%s type=%s class=%s session=%s",
                 task["id"], task["task_type"], task["model_class"], task.get("session_id"))
        processed = await self._process(task)
        # If the task was deferred (capacity issue), return False so the
        # caller sleeps the poll interval before re-trying. Otherwise we
        # busy-spin claiming the same deferred task back-to-back.
        return processed

    async def _process(self, task: dict) -> bool:
        """Process one claimed task.

        Returns True if the task ran (done, failed, or requeued-for-retry),
        False if it was deferred — the caller uses that to decide whether to
        sleep before claiming the next task.
        """
        task_id = str(task["id"])
        model_class = task["model_class"]
        requested = task.get("requested_model")
        priority = int(task.get("priority") or 5)
        payload = task["payload"] or {}

        # 1. Plan placement (priority-aware).
        placement = self.placement.place(
            model_class=model_class,
            requested_model=requested,
            priority=priority,
        )
        if placement.action == PlacementAction.DEFER:
            log.warning("[worker] %s deferred: %s", task_id, placement.reason)
            await self._handle_deferred(task_id, reason=placement.reason)
            return False

        # 2. Make sure model is awake.
        try:
            await self.lifecycle.apply(placement)
        except LifecycleError as e:
            log.warning("[worker] %s lifecycle failed: %s", task_id, e)
            await self._handle_transient(task_id, str(e))
            return True

        # 3. Dispatch.
        model = placement.model
        node = placement.node
        self.fleet.inc_in_flight(model.id, node.id)
        try:
            data, meta = await self.dispatcher.chat(model=model, node=node, payload=payload)
        except TransientDispatchError as e:
            log.warning("[worker] %s transient dispatch error: %s", task_id, e)
            # Try cloud fallback if operator has enabled it.
            handled = await self._try_cloud_then_retry(task_id, payload, original_err=str(e),
                                                      placed_node=node.id, placed_model=model.id)
            if not handled:
                await self._handle_transient(task_id, f"local dispatch transient: {e}")
            return True
        except DispatchError as e:
            log.error("[worker] %s permanent dispatch error: %s", task_id, e)
            await db.mark_failed(self._pg, task_id,
                                 error_msg=f"dispatch: {e}",
                                 assigned_node=node.id, assigned_model=model.id)
            return True
        finally:
            self.fleet.dec_in_flight(model.id, node.id)
            self.fleet.touch(model.id, node.id)

        # 4. Persist result.
        await db.mark_done(
            self._pg, task_id,
            result=data,
            assigned_node=node.id,
            assigned_model=model.id,
            duration_ms=meta.get("duration_ms"),
            tokens_in=meta.get("tokens_in"),
            tokens_out=meta.get("tokens_out"),
        )
        log.info("[worker] %s done on %s@%s in %sms",
                 task_id, model.id, node.id, meta.get("duration_ms"))

        # 5. Optional callback to producer.
        cb = task.get("callback_url")
        if cb:
            await self._fire_callback(cb, task_id)
        return True

    # ── Failure paths ───────────────────────────────────────────

    async def _handle_deferred(self, task_id: str, *, reason: str) -> None:
        """A deferred task is put back to 'queued' so the worker tries again
        on a future tick. To avoid infinite loops when no path to placement
        exists (e.g. an untracked GPU consumer is holding budget RM cannot
        reclaim), we bound BOTH the deferral count and the task's total age.
        Exceeding either fails the task with the placement diagnostic so the
        operator can see what's holding budget."""
        kept, count = await db.mark_deferred(
            self._pg, task_id,
            reason=reason,
            max_deferrals=30,   # ~60s of placement attempts at 2s poll
            max_age_s=300,      # 5 min hard ceiling
        )
        if kept:
            log.warning("[worker] %s deferred (count=%d): %s",
                        task_id, count, reason.splitlines()[0])
        else:
            log.error("[worker] %s FAILED after %d deferrals — no path to placement:\n%s",
                      task_id, count, reason)

    async def _handle_transient(self, task_id: str, error: str) -> None:
        kept = await db.mark_retry(self._pg, task_id, error_msg=error)
        if kept:
            log.info("[worker] %s requeued (retry)", task_id)
        else:
            log.warning("[worker] %s exceeded max_retries → failed", task_id)

    async def _try_cloud_then_retry(
        self,
        task_id: str,
        payload: dict,
        *,
        original_err: str,
        placed_node: str,
        placed_model: str,
    ) -> bool:
        """If cloud fallback is enabled and within caps, use it. Returns True if
        we successfully marked the task done via cloud."""
        if not self.cloud.enabled:
            return False
        ok, reason = await self.cloud.can_use()
        if not ok:
            log.info("[worker] cloud unavailable for %s: %s", task_id, reason)
            return False
        try:
            data, meta = await self.cloud.chat(pg=self._pg, payload=payload)
        except CloudUnavailable as e:
            log.warning("[worker] cloud call refused for %s: %s", task_id, e)
            return False
        except Exception as e:
            log.error("[worker] cloud call failed for %s: %s", task_id, e)
            return False
        await db.mark_done(
            self._pg, task_id,
            result=data,
            assigned_node=placed_node,
            assigned_model=placed_model + "+cloud",
            duration_ms=meta.get("duration_ms"),
            tokens_in=meta.get("tokens_in"),
            tokens_out=meta.get("tokens_out"),
            used_cloud=True,
        )
        log.warning("[worker] %s served via CLOUD (local err: %s)", task_id, original_err)
        return True

    async def _fire_callback(self, url: str, task_id: str) -> None:
        try:
            async with httpx.AsyncClient(timeout=10) as c:
                await c.post(url, json={"task_id": task_id, "status": "done"})
        except Exception as e:
            log.warning("[worker] callback %s for %s failed: %s", url, task_id, e)
