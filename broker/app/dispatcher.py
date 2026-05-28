"""Dispatcher — once a task has a placed-and-awake model, actually run it.

Speaks OpenAI-compatible /v1/chat/completions directly to the vLLM HTTP
server on the chosen node. Wraps the call with timeout, error mapping,
and token counts for accounting.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from .config import ModelSpec, NodeSpec, Settings
from .lifecycle import node_host

log = logging.getLogger("vllm_fleet_broker.dispatcher")


class DispatchError(RuntimeError):
    """Raised when the model returned a non-200 or non-JSON response."""


class TransientDispatchError(DispatchError):
    """Connection-level error or 5xx — eligible for retry."""


class Dispatcher:
    def __init__(self, settings: Settings):
        self.timeout_s = settings.vllm_chat_timeout_s

    async def chat(
        self,
        *,
        model: ModelSpec,
        node: NodeSpec,
        payload: dict[str, Any],
    ) -> tuple[dict, dict]:
        """Run a chat completion. Returns (response_dict, metadata).

        payload should be a chat-completions body (must include `messages`).
        We force model name = our internal id's served path, since the
        vLLM server knows itself by `model.path` (HF id).
        """
        body = dict(payload)
        body["model"] = model.path
        body.setdefault("max_tokens", 1024)
        body.setdefault("temperature", 0.2)

        url = f"http://{node_host(node)}:{model.port}/v1/chat/completions"
        t0 = time.time()
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as c:
                r = await c.post(url, json=body)
        except (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError, httpx.NetworkError) as e:
            raise TransientDispatchError(f"transport error: {type(e).__name__}: {e}") from e

        dt_ms = int((time.time() - t0) * 1000)
        if r.status_code in (429, 500, 502, 503, 504):
            raise TransientDispatchError(f"{model.id}@{node.id} returned {r.status_code}: {r.text[:200]}")
        if r.status_code != 200:
            raise DispatchError(f"{model.id}@{node.id} returned {r.status_code}: {r.text[:300]}")

        try:
            data = r.json()
        except Exception as e:
            raise DispatchError(f"non-json response: {e}: {r.text[:200]}")

        usage = data.get("usage") or {}
        meta = {
            "duration_ms": dt_ms,
            "tokens_in":  usage.get("prompt_tokens"),
            "tokens_out": usage.get("completion_tokens"),
        }
        return data, meta
