"""Postgres helpers and task_queue repository.

Mirrors the project convention: a single cached AsyncConnection, autocommit
mode, dict_row factory. No connection pool — one connection is plenty for
the resource-manager's single worker.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from typing import Any, Optional

import psycopg
import psycopg.rows
import psycopg.types.json

log = logging.getLogger("vllm_fleet_broker.db")

_pg: Optional[psycopg.AsyncConnection] = None


async def get_pg(url: str) -> psycopg.AsyncConnection:
    """Return a cached async Postgres connection. Re-opens if closed."""
    global _pg
    if _pg is None or _pg.closed:
        _pg = await psycopg.AsyncConnection.connect(
            url,
            autocommit=True,
            row_factory=psycopg.rows.dict_row,
            connect_timeout=10,
        )
        log.info("pg connection opened")
    return _pg


async def new_pg(url: str) -> psycopg.AsyncConnection:
    """Open a NEW, dedicated async Postgres connection.

    Use this when you need a connection that won't be shared across
    coroutines — e.g. each parallel worker loop holds its own connection
    because psycopg's async connection is not safe for concurrent use
    even though task claims rely on FOR UPDATE SKIP LOCKED.
    """
    conn = await psycopg.AsyncConnection.connect(
        url,
        autocommit=True,
        row_factory=psycopg.rows.dict_row,
        connect_timeout=10,
    )
    log.info("pg connection opened (dedicated)")
    return conn


async def close_pg() -> None:
    global _pg
    if _pg is not None and not _pg.closed:
        await _pg.close()
        log.info("pg connection closed")
    _pg = None


# ── Schema bootstrap ──────────────────────────────────────────────
#
# Safety net so a fresh install (or a missed migration) doesn't crash the
# resource-manager on first boot. The official migration is
# infrastructure/postgres/migrations/006_task_queue.sql — this is a verbatim
# CREATE-IF-NOT-EXISTS copy of the same schema.

_BOOTSTRAP_SQL = """
CREATE TABLE IF NOT EXISTS task_queue (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    task_type       TEXT NOT NULL,
    model_class     TEXT NOT NULL,
    payload         JSONB NOT NULL,
    session_id      TEXT,
    priority        INT  NOT NULL DEFAULT 5 CHECK (priority BETWEEN 1 AND 10),
    requested_model TEXT,
    status          TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'running', 'done', 'failed', 'deferred', 'cancelled')),
    retry_count     INT  NOT NULL DEFAULT 0,
    max_retries     INT  NOT NULL DEFAULT 3,
    deferral_count  INT  NOT NULL DEFAULT 0,
    result          JSONB,
    error_msg       TEXT,
    tokens_in       INT,
    tokens_out      INT,
    duration_ms     INT,
    assigned_node   TEXT,
    assigned_model  TEXT,
    used_cloud      BOOLEAN NOT NULL DEFAULT FALSE,
    source_table    TEXT,
    source_id       UUID,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at      TIMESTAMPTZ,
    completed_at    TIMESTAMPTZ,
    callback_url    TEXT
);
-- Idempotent column add for upgrades from pre-deferral-count schema.
ALTER TABLE task_queue ADD COLUMN IF NOT EXISTS deferral_count INT NOT NULL DEFAULT 0;
CREATE INDEX IF NOT EXISTS idx_task_queue_pickup
    ON task_queue (priority, created_at) WHERE status = 'queued';
CREATE INDEX IF NOT EXISTS idx_task_queue_source
    ON task_queue (source_table, source_id);
CREATE INDEX IF NOT EXISTS idx_task_queue_session_active
    ON task_queue (session_id, assigned_model)
    WHERE session_id IS NOT NULL AND status IN ('queued', 'running');
CREATE INDEX IF NOT EXISTS idx_task_queue_status ON task_queue (status);

CREATE TABLE IF NOT EXISTS cloud_fallback_spend (
    day             DATE PRIMARY KEY,
    total_usd       NUMERIC(10, 6) NOT NULL DEFAULT 0,
    total_calls     INT NOT NULL DEFAULT 0,
    last_call_at    TIMESTAMPTZ
);
"""


async def ensure_schema(pg: psycopg.AsyncConnection) -> None:
    """Idempotent schema bootstrap. Safe to call every startup."""
    await pg.execute(_BOOTSTRAP_SQL)
    log.info("schema bootstrap ok (task_queue, cloud_fallback_spend)")


# ── task_queue repository ──────────────────────────────────────────

# Statuses understood across the system.
ST_QUEUED    = "queued"
ST_RUNNING   = "running"
ST_DONE      = "done"
ST_FAILED    = "failed"
ST_DEFERRED  = "deferred"
ST_CANCELLED = "cancelled"


async def enqueue(
    pg: psycopg.AsyncConnection,
    *,
    task_type: str,
    model_class: str,
    payload: dict,
    priority: int = 5,
    session_id: Optional[str] = None,
    requested_model: Optional[str] = None,
    max_retries: int = 3,
    source_table: Optional[str] = None,
    source_id: Optional[uuid.UUID | str] = None,
    callback_url: Optional[str] = None,
) -> str:
    """Insert a task. Returns the new task id (string UUID)."""
    row = await (
        await pg.execute(
            """
            INSERT INTO task_queue
                (task_type, model_class, payload, priority, session_id,
                 requested_model, max_retries, source_table, source_id, callback_url)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                task_type,
                model_class,
                psycopg.types.json.Jsonb(payload),
                priority,
                session_id,
                requested_model,
                max_retries,
                source_table,
                str(source_id) if source_id is not None else None,
                callback_url,
            ),
        )
    ).fetchone()
    return str(row["id"])


async def claim_next(
    pg: psycopg.AsyncConnection,
    *,
    eligible_classes: list[str],
) -> Optional[dict[str, Any]]:
    """Atomically pick the next queued task whose model_class we can serve.

    Uses FOR UPDATE SKIP LOCKED so multiple workers (today: one, but future-
    proof) can't double-claim. The transaction is closed by autocommit on the
    UPDATE that follows.
    """
    if not eligible_classes:
        return None

    async with pg.transaction():
        row = await (
            await pg.execute(
                """
                SELECT * FROM task_queue
                WHERE status = 'queued'
                  AND model_class = ANY(%s)
                ORDER BY priority ASC, created_at ASC
                FOR UPDATE SKIP LOCKED
                LIMIT 1
                """,
                (eligible_classes,),
            )
        ).fetchone()
        if row is None:
            return None
        await pg.execute(
            "UPDATE task_queue SET status='running', started_at=NOW() WHERE id = %s",
            (row["id"],),
        )
        row["status"] = ST_RUNNING
    return row


async def mark_done(
    pg: psycopg.AsyncConnection,
    task_id: str,
    *,
    result: dict,
    assigned_node: str,
    assigned_model: str,
    duration_ms: Optional[int] = None,
    tokens_in: Optional[int] = None,
    tokens_out: Optional[int] = None,
    used_cloud: bool = False,
) -> None:
    await pg.execute(
        """
        UPDATE task_queue
        SET status='done',
            result=%s,
            assigned_node=%s,
            assigned_model=%s,
            duration_ms=%s,
            tokens_in=%s,
            tokens_out=%s,
            used_cloud=%s,
            completed_at=NOW(),
            error_msg=NULL
        WHERE id = %s
        """,
        (
            psycopg.types.json.Jsonb(result),
            assigned_node,
            assigned_model,
            duration_ms,
            tokens_in,
            tokens_out,
            used_cloud,
            task_id,
        ),
    )


async def mark_failed(
    pg: psycopg.AsyncConnection,
    task_id: str,
    *,
    error_msg: str,
    assigned_node: Optional[str] = None,
    assigned_model: Optional[str] = None,
) -> None:
    await pg.execute(
        """
        UPDATE task_queue
        SET status='failed',
            error_msg=%s,
            assigned_node=COALESCE(%s, assigned_node),
            assigned_model=COALESCE(%s, assigned_model),
            completed_at=NOW()
        WHERE id = %s
        """,
        (error_msg[:1000], assigned_node, assigned_model, task_id),
    )


async def mark_deferred(
    pg: psycopg.AsyncConnection,
    task_id: str,
    *,
    reason: str,
    max_deferrals: int = 30,
    max_age_s: int = 300,
) -> tuple[bool, int]:
    """Push a task back to 'queued' after a placement DEFER.

    Increments deferral_count. If the task has been deferred more than
    max_deferrals times OR has existed for more than max_age_s, marks it
    failed instead of looping forever. Returns (kept_in_queue, deferral_count).

    This is what stops the "task defers infinitely while RM has no path
    to placement" failure mode. The error_msg on the failed row contains
    the diagnostic the placement engine produced.
    """
    row = await (
        await pg.execute(
            """
            UPDATE task_queue
            SET deferral_count = deferral_count + 1,
                status = CASE
                    WHEN deferral_count + 1 > %s
                      OR created_at < NOW() - (%s || ' seconds')::interval
                    THEN 'failed' ELSE 'queued'
                END,
                started_at = NULL,
                error_msg = %s,
                completed_at = CASE
                    WHEN deferral_count + 1 > %s
                      OR created_at < NOW() - (%s || ' seconds')::interval
                    THEN NOW() ELSE NULL
                END
            WHERE id = %s
            RETURNING status, deferral_count
            """,
            (max_deferrals, max_age_s, f"deferred: {reason}"[:2000],
             max_deferrals, max_age_s, task_id),
        )
    ).fetchone()
    if row is None:
        return False, 0
    return row["status"] == "queued", int(row["deferral_count"])


async def mark_retry(
    pg: psycopg.AsyncConnection,
    task_id: str,
    *,
    error_msg: str,
) -> bool:
    """Increment retry_count and put task back on the queue.

    Returns True if task is now queued for retry, False if max retries hit
    (in which case it has been marked 'failed').
    """
    row = await (
        await pg.execute(
            """
            UPDATE task_queue
            SET retry_count = retry_count + 1,
                error_msg = %s,
                status = CASE WHEN retry_count + 1 >= max_retries THEN 'failed' ELSE 'queued' END,
                started_at = NULL,
                completed_at = CASE WHEN retry_count + 1 >= max_retries THEN NOW() ELSE NULL END
            WHERE id = %s
            RETURNING status, retry_count, max_retries
            """,
            (error_msg[:1000], task_id),
        )
    ).fetchone()
    return row is not None and row["status"] == "queued"


async def reset_orphan_running(pg: psycopg.AsyncConnection) -> int:
    """On startup, any task stuck in 'running' is from a crashed prior worker.

    Push them back to 'queued' so we'll retry. retry_count is incremented to
    avoid infinite loops on a poison pill.
    """
    row = await (
        await pg.execute(
            """
            UPDATE task_queue
            SET status='queued',
                retry_count=retry_count+1,
                started_at=NULL,
                error_msg=COALESCE(error_msg, '') || ' [reset on rm startup]'
            WHERE status='running'
            RETURNING id
            """
        )
    ).fetchall()
    return len(row)


async def expire_stuck_running(
    pg: psycopg.AsyncConnection,
    *,
    timeout_s: int,
) -> int:
    """Push tasks that have been 'running' for longer than the deadline back
    to retry. Called by the watchdog."""
    row = await (
        await pg.execute(
            """
            UPDATE task_queue
            SET status='queued',
                retry_count=retry_count+1,
                started_at=NULL,
                error_msg=COALESCE(error_msg, '') || ' [stuck >%s s, retried]'
            WHERE status='running' AND started_at < NOW() - (%s || ' seconds')::interval
            RETURNING id
            """,
            (timeout_s, timeout_s),
        )
    ).fetchall()
    return len(row)


async def get_task(pg: psycopg.AsyncConnection, task_id: str) -> Optional[dict]:
    row = await (
        await pg.execute("SELECT * FROM task_queue WHERE id = %s", (task_id,))
    ).fetchone()
    return row


async def status_counts(pg: psycopg.AsyncConnection) -> dict[str, int]:
    rows = await (
        await pg.execute(
            "SELECT status, COUNT(*) AS n FROM task_queue GROUP BY status"
        )
    ).fetchall()
    return {r["status"]: r["n"] for r in rows}


async def active_session_models(
    pg: psycopg.AsyncConnection,
    *,
    within_minutes: int = 30,
) -> set[str]:
    """Which model ids have an active session right now? An active session is
    any task with session_id set whose status is queued/running or which
    completed within `within_minutes`. Used to keep session-aware models warm."""
    rows = await (
        await pg.execute(
            """
            SELECT DISTINCT assigned_model FROM task_queue
            WHERE session_id IS NOT NULL
              AND assigned_model IS NOT NULL
              AND (
                status IN ('queued', 'running')
                OR completed_at > NOW() - (%s || ' minutes')::interval
              )
            """,
            (within_minutes,),
        )
    ).fetchall()
    return {r["assigned_model"] for r in rows if r["assigned_model"]}
