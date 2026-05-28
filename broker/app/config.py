"""Centralised settings, loaded from environment + YAML registries."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

# ── Logging ──────────────────────────────────────────────────────

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format="%(asctime)s  %(name)-30s  %(levelname)-5s  %(message)s",
)
log = logging.getLogger("vllm_fleet_broker.config")


# ── Settings (env-driven) ────────────────────────────────────────

@dataclass(frozen=True)
class Settings:
    postgres_url: str
    redis_url: str
    port: int
    worker_poll_interval_s: float
    watcher_interval_s: float
    watchdog_interval_s: float
    stuck_task_timeout_s: int
    config_dir: Path

    # Cloud fallback — off by default.
    cloud_fallback_enabled: bool
    cloud_fallback_daily_usd_cap: float
    cloud_fallback_daily_calls_cap: int
    openrouter_api_key: str
    openrouter_url: str

    # vLLM call timeouts (seconds).
    vllm_chat_timeout_s: float
    node_agent_timeout_s: float

    # Concurrency knobs. worker_concurrency = number of independent worker
    # loops (each with its own pg connection) claiming tasks from the queue.
    # max_in_flight_per_model = soft cap on concurrent in-flight requests to
    # a single (model, node) so we cannot exhaust vLLM's KV cache. vLLM has
    # its own internal queueing as the hard backstop; this just keeps a
    # comfortable headroom.
    worker_concurrency: int
    max_in_flight_per_model: int


def load_settings() -> Settings:
    return Settings(
        postgres_url=os.environ["POSTGRES_URL"],
        redis_url=os.environ.get("REDIS_URL", "redis://redis:6379/0"),
        port=int(os.environ.get("PORT", "18792")),
        worker_poll_interval_s=float(os.environ.get("WORKER_POLL_INTERVAL_S", "2.0")),
        watcher_interval_s=float(os.environ.get("WATCHER_INTERVAL_S", "5.0")),
        watchdog_interval_s=float(os.environ.get("WATCHDOG_INTERVAL_S", "30.0")),
        stuck_task_timeout_s=int(os.environ.get("STUCK_TASK_TIMEOUT_S", "900")),  # 15 min
        config_dir=Path(os.environ.get("CONFIG_DIR", "/app/config")),
        cloud_fallback_enabled=os.environ.get("EMERGENCY_CLOUD_FALLBACK", "0").lower() in ("1", "true", "yes"),
        cloud_fallback_daily_usd_cap=float(os.environ.get("CLOUD_FALLBACK_DAILY_USD_CAP", "5.0")),
        cloud_fallback_daily_calls_cap=int(os.environ.get("CLOUD_FALLBACK_DAILY_CALLS_CAP", "100")),
        openrouter_api_key=os.environ.get("OPENROUTER_API_KEY", ""),
        openrouter_url=os.environ.get("OPENROUTER_CLOUD_URL", "https://openrouter.ai/api/v1/chat/completions"),
        vllm_chat_timeout_s=float(os.environ.get("VLLM_CHAT_TIMEOUT_S", "300.0")),
        node_agent_timeout_s=float(os.environ.get("NODE_AGENT_TIMEOUT_S", "30.0")),
        worker_concurrency=max(1, int(os.environ.get("WORKER_CONCURRENCY", "4"))),
        max_in_flight_per_model=max(1, int(os.environ.get("MAX_IN_FLIGHT_PER_MODEL", "8"))),
    )


# ── Model + node registries (YAML) ───────────────────────────────

@dataclass(frozen=True)
class ModelSpec:
    id: str
    service_name: str
    port: int
    path: str
    estimated_vram_gb: float
    tensor_parallel_size: int
    max_context: int
    classes: tuple[str, ...]
    sleep_after_idle_s: int
    evict_after_sleep_s: int
    session_aware: bool
    allowed_nodes: tuple[str, ...] = ()       # empty = any
    # Lifecycle kind controls which control plane the LifecycleManager uses:
    #   - "sleep_wake":  host systemd vLLM unit with /sleep + /wake_up
    #                    (existing behaviour — full state machine)
    #   - "start_stop":  docker container without a sleep API. Only AWAKE
    #                    (container running) and COLD (container stopped)
    #                    are reachable; "sleep" is a no-op, "evict" stops
    #                    the container.
    # Both kinds share the placement engine.
    lifecycle: str = "sleep_wake"
    # For start_stop services, the docker container name to control via
    # node-agent /containers/<name>/{start,stop,status}. Defaults to id.
    container_name: str = ""
    # For start_stop services, vLLM /v1/models discovery doesn't apply
    # (they don't speak OpenAI). The node-agent's container status is the
    # source of truth.
    health_kind: str = "vllm"  # "vllm" | "http" | "container_only"
    health_path: str = "/v1/models"

    def serves(self, model_class: str) -> bool:
        return model_class in self.classes

    @property
    def is_sleep_capable(self) -> bool:
        return self.lifecycle == "sleep_wake"

    @property
    def effective_container_name(self) -> str:
        return self.container_name or self.id


@dataclass(frozen=True)
class NodeSpec:
    id: str
    agent_url: str
    total_vram_gb: float
    safe_vram_gb: float
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Registry:
    models: tuple[ModelSpec, ...]
    nodes: tuple[NodeSpec, ...]

    def model_by_id(self, id_: str) -> Optional[ModelSpec]:
        return next((m for m in self.models if m.id == id_), None)

    def models_for_class(self, model_class: str) -> list[ModelSpec]:
        return [m for m in self.models if m.serves(model_class)]

    def node_by_id(self, id_: str) -> Optional[NodeSpec]:
        return next((n for n in self.nodes if n.id == id_), None)

    @property
    def model_ids(self) -> list[str]:
        return [m.id for m in self.models]


@dataclass(frozen=True)
class PriorityPolicy:
    """Default priorities for task_type strings, plus a global default.

    The caller of /tasks (and /allocate) can override with an explicit
    priority. If they don't, RM looks up the task_type here. If the
    task_type is unknown, it falls back to `default`.
    """
    default: int = 5
    # Stored as a tuple of (task_type, priority) pairs so the dataclass
    # stays hashable / frozen-friendly. for_task_type() does the lookup.
    overrides: tuple[tuple[str, int], ...] = ()

    def for_task_type(self, task_type: str) -> int:
        for tt, pri in self.overrides:
            if tt == task_type:
                return pri
        return self.default


def load_priorities(config_dir: Path) -> PriorityPolicy:
    """Load priorities.yaml. If the file doesn't exist, return defaults so
    existing deployments without the file behave exactly as before."""
    path = config_dir / "priorities.yaml"
    if not path.exists():
        log.info("priorities.yaml not found (using default=5 for all task_types)")
        return PriorityPolicy()
    with path.open() as f:
        doc = yaml.safe_load(f) or {}
    default = int(doc.get("default", 5))
    overrides = tuple(
        (str(tt), int(pri))
        for tt, pri in (doc.get("by_task_type") or {}).items()
    )
    log.info("priorities loaded: default=%d, %d task_type override(s)",
             default, len(overrides))
    return PriorityPolicy(default=default, overrides=overrides)


def load_registry(config_dir: Path) -> Registry:
    models_path = config_dir / "models.yaml"
    nodes_path  = config_dir / "nodes.yaml"

    with models_path.open() as f:
        m_doc = yaml.safe_load(f)
    with nodes_path.open() as f:
        n_doc = yaml.safe_load(f)

    models = tuple(
        ModelSpec(
            id=m["id"],
            service_name=m.get("service_name", ""),
            port=int(m.get("port", 0)),
            path=m.get("path", ""),
            estimated_vram_gb=float(m["estimated_vram_gb"]),
            tensor_parallel_size=int(m.get("tensor_parallel_size", 1)),
            max_context=int(m.get("max_context", 32768)),
            classes=tuple(m["classes"]),
            sleep_after_idle_s=int(m.get("sleep_after_idle_s", 300)),
            evict_after_sleep_s=int(m.get("evict_after_sleep_s", 3600)),
            session_aware=bool(m.get("session_aware", False)),
            allowed_nodes=tuple(m.get("allowed_nodes", ())),
            lifecycle=m.get("lifecycle", "sleep_wake"),
            container_name=m.get("container_name", ""),
            health_kind=m.get("health_kind", "vllm"),
            health_path=m.get("health_path", "/v1/models"),
        )
        for m in m_doc.get("models", [])
    )

    nodes = tuple(
        NodeSpec(
            id=n["id"],
            agent_url=n["agent_url"].rstrip("/"),
            total_vram_gb=float(n["total_vram_gb"]),
            safe_vram_gb=float(n["safe_vram_gb"]),
            tags=tuple(n.get("tags", ())),
        )
        for n in n_doc.get("nodes", [])
    )

    log.info("registry loaded: %d models, %d nodes", len(models), len(nodes))
    for m in models:
        log.info("  model %-12s vram=%.0fGB tp=%d classes=%s",
                 m.id, m.estimated_vram_gb, m.tensor_parallel_size, list(m.classes))
    for n in nodes:
        log.info("  node  %-12s safe=%.0fGB agent=%s", n.id, n.safe_vram_gb, n.agent_url)
    return Registry(models=models, nodes=nodes)
