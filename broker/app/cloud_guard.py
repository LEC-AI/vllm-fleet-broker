"""CloudGuard — last-resort cloud fallback with daily cost + call caps.

Off by default. Operator must explicitly set EMERGENCY_CLOUD_FALLBACK=1
and provide an OpenRouter API key.

Both Redis (fast counters) and Postgres (durable audit) track the daily
spend so an operator can see exactly what cloud cost was incurred and when.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any, Optional

import httpx
import psycopg
import redis.asyncio as aredis

from .config import Settings

log = logging.getLogger("vllm_fleet_broker.cloud_guard")

# Rough per-1k-token price for the cloud fallback model. Conservative —
# Haiku 4.5 input is ~$1/Mtok, output ~$5/Mtok. We use a blended estimate.
_PRICE_PER_1K_INPUT  = 0.001
_PRICE_PER_1K_OUTPUT = 0.005

# Default cloud fallback model — small + cheap.
_FALLBACK_MODEL = "anthropic/claude-haiku-4.5"


class CloudUnavailable(RuntimeError):
    """Cloud fallback was attempted but cannot be used (disabled or cap hit)."""


class CloudGuard:
    def __init__(self, settings: Settings, redis: aredis.Redis):
        self.s = settings
        self.r = redis

    @property
    def enabled(self) -> bool:
        return self.s.cloud_fallback_enabled and bool(self.s.openrouter_api_key)

    async def can_use(self) -> tuple[bool, str]:
        """Returns (allowed, reason). Reason explains why if not allowed."""
        if not self.s.cloud_fallback_enabled:
            return False, "EMERGENCY_CLOUD_FALLBACK not set"
        if not self.s.openrouter_api_key:
            return False, "OPENROUTER_API_KEY missing"

        day_key, usd_key, calls_key = self._keys()
        spent = float(await self.r.get(usd_key) or 0)
        calls = int(await self.r.get(calls_key) or 0)
        if spent >= self.s.cloud_fallback_daily_usd_cap:
            return False, f"daily $ cap hit (${spent:.2f} ≥ ${self.s.cloud_fallback_daily_usd_cap:.2f})"
        if calls >= self.s.cloud_fallback_daily_calls_cap:
            return False, f"daily call cap hit ({calls} ≥ {self.s.cloud_fallback_daily_calls_cap})"
        return True, "ok"

    async def chat(
        self,
        *,
        pg: psycopg.AsyncConnection,
        payload: dict[str, Any],
    ) -> tuple[dict, dict]:
        """Make a cloud chat-completions call. Caller must have called can_use
        first. Returns (response, metadata)."""
        ok, reason = await self.can_use()
        if not ok:
            raise CloudUnavailable(reason)

        body = dict(payload)
        body["model"] = _FALLBACK_MODEL
        body.setdefault("max_tokens", 1024)
        body.setdefault("temperature", 0.2)

        headers = {
            "Authorization": f"Bearer {self.s.openrouter_api_key}",
            "HTTP-Referer": "https://localhost",
            "X-Title": "vllm-fleet-broker resource-manager",
        }
        t0 = time.time()
        async with httpx.AsyncClient(timeout=120) as c:
            r = await c.post(self.s.openrouter_url, headers=headers, json=body)
        dt_ms = int((time.time() - t0) * 1000)

        if r.status_code != 200:
            raise CloudUnavailable(f"cloud returned {r.status_code}: {r.text[:200]}")
        data = r.json()
        usage = data.get("usage") or {}
        tokens_in  = int(usage.get("prompt_tokens") or 0)
        tokens_out = int(usage.get("completion_tokens") or 0)
        est_usd = (
            (tokens_in  / 1000.0) * _PRICE_PER_1K_INPUT +
            (tokens_out / 1000.0) * _PRICE_PER_1K_OUTPUT
        )

        await self._record_spend(pg, usd=est_usd)

        meta = {
            "duration_ms": dt_ms,
            "tokens_in":  tokens_in,
            "tokens_out": tokens_out,
            "estimated_usd": est_usd,
        }
        log.warning("[cloud] used %s tokens_in=%d tokens_out=%d est=$%.4f",
                    _FALLBACK_MODEL, tokens_in, tokens_out, est_usd)
        return data, meta

    # ── Internals ──────────────────────────────────────────────

    def _keys(self) -> tuple[str, str, str]:
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return day, f"cloud_spend:usd:{day}", f"cloud_spend:calls:{day}"

    async def _record_spend(self, pg: psycopg.AsyncConnection, *, usd: float) -> None:
        day, usd_key, calls_key = self._keys()
        # Redis (fast counters, 48 h TTL so we span midnight reads).
        try:
            await self.r.incrbyfloat(usd_key, usd)
            await self.r.expire(usd_key, 172_800)
            await self.r.incr(calls_key)
            await self.r.expire(calls_key, 172_800)
        except Exception as e:
            log.warning("[cloud] redis spend tracking failed: %s", e)

        # Postgres (durable audit).
        try:
            await pg.execute(
                """
                INSERT INTO cloud_fallback_spend (day, total_usd, total_calls, last_call_at)
                VALUES (%s::date, %s, 1, NOW())
                ON CONFLICT (day) DO UPDATE SET
                    total_usd  = cloud_fallback_spend.total_usd + EXCLUDED.total_usd,
                    total_calls = cloud_fallback_spend.total_calls + 1,
                    last_call_at = NOW()
                """,
                (day, usd),
            )
        except Exception as e:
            log.warning("[cloud] pg spend tracking failed: %s", e)
