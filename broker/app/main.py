"""vllm-fleet-broker entrypoint.

Starts the HTTP API and three background asyncio tasks:
  • UtilizationWatcher — polls node-agents for GPU state
  • Worker            — claims and processes tasks
  • Watchdog          — sleeps/evicts idle models, requeues stuck tasks
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

import redis.asyncio as aredis
from fastapi import FastAPI

from . import db
from .allocator import Allocator
from .api import make_router
from .cloud_guard import CloudGuard
from .config import load_priorities, load_registry, load_settings
from .dispatcher import Dispatcher
from .fleet import Fleet
from .lifecycle import LifecycleManager
from .placement import PlacementEngine
from .watcher import UtilizationWatcher
from .watchdog import Watchdog
from .worker import Worker

log = logging.getLogger("vllm_fleet_broker.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    registry = load_registry(settings.config_dir)
    priorities = load_priorities(settings.config_dir)
    fleet = Fleet(registry)
    placement = PlacementEngine(
        registry, fleet,
        max_in_flight_per_model=settings.max_in_flight_per_model,
    )
    lifecycle = LifecycleManager(registry, fleet, settings)
    dispatcher = Dispatcher(settings)
    redis_client = aredis.from_url(settings.redis_url, decode_responses=True)
    cloud = CloudGuard(settings, redis_client)
    watcher = UtilizationWatcher(registry, fleet, settings)
    watchdog = Watchdog(registry, fleet, lifecycle, settings)
    allocator = Allocator(
        registry=registry,
        fleet=fleet,
        placement=placement,
        lifecycle=lifecycle,
        settings=settings,
    )
    # Parallel workers — each gets its own pg connection so concurrent
    # claim_next + status-update transactions don't share a connection
    # (psycopg async is not coroutine-safe on a single connection).
    workers: list[Worker] = []
    for i in range(settings.worker_concurrency):
        w = Worker(
            settings=settings,
            registry=registry,
            fleet=fleet,
            placement=placement,
            lifecycle=lifecycle,
            dispatcher=dispatcher,
            cloud=cloud,
        )
        workers.append(w)

    pg = await db.get_pg(settings.postgres_url)
    await db.ensure_schema(pg)
    n = await db.reset_orphan_running(pg)
    if n:
        log.warning("startup: requeued %d orphaned-running task(s) from previous crash", n)
    # Worker 0 reuses the cached connection; the rest get dedicated ones.
    workers[0].attach_pg(pg)
    for w in workers[1:]:
        w.attach_pg(await db.new_pg(settings.postgres_url))
    watchdog.attach_pg(pg)
    log.info("workers ready: %d parallel loop(s), max_in_flight_per_model=%d",
             len(workers), settings.max_in_flight_per_model)

    # Stash on app.state for API access.
    app.state.settings = settings
    app.state.registry = registry
    app.state.fleet = fleet
    app.state.allocator = allocator
    app.state.redis = redis_client

    # Mount routes — done here so the router has access to the live
    # registry/fleet/allocator from this lifespan scope.
    async def _get_pg():
        return await db.get_pg(settings.postgres_url)

    app.include_router(
        make_router(
            settings=settings,
            registry=registry,
            fleet=fleet,
            allocator=allocator,
            priorities=priorities,
            get_pg=_get_pg,
        )
    )

    # Periodic lease sweep — runs alongside the watchdog tick.
    async def _lease_sweeper():
        while True:
            try:
                expired = await allocator.sweep_expired()
                if expired:
                    log.info("[allocator] swept %d expired lease(s)", expired)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.warning("[allocator] sweep error: %s", e)
            await asyncio.sleep(30)

    # Periodic registration sweep — drops services whose heartbeat TTL
    # has lapsed so they stop holding placement budget.
    async def _registry_sweeper():
        while True:
            try:
                async with fleet.lock:
                    fleet.purge_expired_registrations()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.warning("[registry] sweep error: %s", e)
            await asyncio.sleep(10)

    tasks = [
        asyncio.create_task(watcher.run(),      name="watcher"),
        asyncio.create_task(watchdog.run(),     name="watchdog"),
        asyncio.create_task(_lease_sweeper(),   name="lease_sweeper"),
        asyncio.create_task(_registry_sweeper(), name="registry_sweeper"),
    ]
    for i, w in enumerate(workers):
        tasks.append(asyncio.create_task(w.run(), name=f"worker-{i}"))
    log.info("vllm-fleet-broker up: %d background tasks", len(tasks))
    try:
        yield
    finally:
        log.info("shutting down…")
        for t in tasks:
            t.cancel()
        for t in tasks:
            try:
                await t
            except asyncio.CancelledError:
                pass
            except Exception as e:
                log.warning("background task %s exited with: %s", t.get_name(), e)
        try:
            await redis_client.aclose()
        except Exception:
            pass
        await db.close_pg()


app = FastAPI(
    title="vllm-fleet-broker",
    description="GPU memory & model-lifecycle scheduler for the DGX Spark cluster.",
    lifespan=lifespan,
)
