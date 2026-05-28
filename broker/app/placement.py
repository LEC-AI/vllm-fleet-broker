"""Placement engine — decide where (and how) to put a model so a task can run.

Encapsulates the OOM-safe placement logic. The worker loop (and the
synchronous /allocate fast-path) call PlacementEngine.place(...) and get
back either a Placement (the model is known-good to dispatch to) or a
Defer (retry later when capacity frees up).

Priority semantics (lower number = higher priority, 1 best, 10 worst):
  • High-priority tasks may PREEMPT awake lower-priority models — i.e. put
    them to sleep — to free VRAM.
  • Equal-priority tasks may evict sleeping (not awake) lower- or equal-
    priority models.
  • Low-priority tasks never preempt anything.

Headroom safety factor: every placement reserves model.vram * HEADROOM,
never claiming more than node.safe_vram_gb.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .config import ModelSpec, NodeSpec, Registry
from .fleet import Fleet, ModelState

log = logging.getLogger("vllm_fleet_broker.placement")

# Multiplier applied to model.estimated_vram_gb when checking if a node can fit it.
HEADROOM = 1.15

# When evicting sleeping models to make room, we free roughly this much per evictee.
SLEEPING_FLOOR_GB = 2.0

# A higher-priority task can preempt an awake model whose owning priority is at
# least this much higher (lower number).  i.e. priority 1 can preempt any task
# with priority >= 3.
PREEMPT_GAP = 2

# Track the highest-priority recent request per (model, node) so we don't
# yo-yo a model between sleeping and awake under contention.
_PRIORITY_OWNER: dict[tuple[str, str], int] = {}


def record_owner_priority(model_id: str, node_id: str, priority: int) -> None:
    """Worker / allocate path call this after a successful placement so we
    know what priority the currently-awake model was raised for."""
    _PRIORITY_OWNER[(model_id, node_id)] = priority


def owner_priority(model_id: str, node_id: str) -> int:
    return _PRIORITY_OWNER.get((model_id, node_id), 10)


class PlacementAction(str, Enum):
    DISPATCH      = "dispatch"           # already awake on a node, just dispatch
    WAKE          = "wake"               # sleeping → wake on existing node
    COLD_LOAD     = "cold_load"          # systemctl start on the chosen node
    EVICT_AND_GO  = "evict_and_go"       # sleep/stop another model first, then place
    PREEMPT_AND_GO = "preempt_and_go"    # sleep an AWAKE lower-priority model, then place
    DEFER         = "defer"              # try again later, can't be done now


@dataclass
class Placement:
    action: PlacementAction
    model: Optional[ModelSpec] = None
    node: Optional[NodeSpec] = None          # primary node (TP=1) or head node (TP=2)
    nodes: list[NodeSpec] = None             # populated for TP>1
    evict: list[tuple[str, str]] = None      # (model_id, node_id) — sleeping models to stop
    preempt: list[tuple[str, str]] = None    # (model_id, node_id) — AWAKE models to sleep
    # Registered services to put to sleep (via control_url POST /sleep) to
    # free VRAM for this placement. (service_id, control_url, vram_gb) tuples.
    preempt_registered: list[tuple[str, str, float]] = None
    reason: str = ""
    # Priority this placement was made for. record_owner_priority is called
    # with this value after lifecycle.apply() completes.
    priority: int = 5


class PlacementEngine:
    def __init__(self, registry: Registry, fleet: Fleet, max_in_flight_per_model: int = 8):
        self.registry = registry
        self.fleet = fleet
        # Soft cap on concurrent in-flight requests per (model, node). Protects
        # vLLM's KV cache headroom under high parallelism; vLLM has its own
        # internal queueing as the hard backstop.
        self.max_in_flight_per_model = max(1, int(max_in_flight_per_model))

    # ── Public API ───────────────────────────────────────────────

    def eligible_classes(self) -> list[str]:
        """Return all model_class strings we can currently serve.

        Used by the worker loop to filter task_queue queries — we don't claim
        a task we have no model for. (Phase 1: every class declared in
        models.yaml is eligible; Phase 2 may add per-class availability gates.)
        """
        classes: set[str] = set()
        for m in self.registry.models:
            classes.update(m.classes)
        return sorted(classes)

    def choose_model(
        self,
        *,
        model_class: str,
        requested_model: Optional[str],
    ) -> Optional[ModelSpec]:
        """Pick which concrete model will serve a class.

        Honour an explicit requested_model if present (and it serves the class).
        Otherwise, when several models serve the class, make a LOAD-AWARE choice:
        prefer the model already awake on the least-loaded healthy node (by GPU
        utilisation, then in-flight count); if none is awake, prefer the model
        whose emptiest allowed healthy node has the most free headroom. This lets
        shared classes (e.g. extraction) offload to whichever node has GPU
        headroom instead of always piling onto the first model in registry order.
        Falls back to registry order when load data is unavailable.
        """
        if requested_model:
            m = self.registry.model_by_id(requested_model)
            if m and m.serves(model_class):
                return m
            log.warning("[placement] requested_model=%s cannot serve class=%s, falling back",
                        requested_model, model_class)
        candidates = self.registry.models_for_class(model_class)
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]

        # Lowest node-load where this model is AWAKE on a healthy node, or None.
        def awake_load(m: ModelSpec):
            best = None
            for node in self._candidate_nodes(m):
                ns = self.fleet.node_status(node.id)
                if not ns.healthy:
                    continue
                ms = self.fleet.model_status(m.id, node.id)
                if ms.state != ModelState.AWAKE:
                    continue
                load = (getattr(ns, "gpu_util_pct", 0) or 0, getattr(ms, "in_flight", 0) or 0)
                if best is None or load < best:
                    best = load
            return best

        awake = [(m, awake_load(m)) for m in candidates]
        awake = [(m, ld) for m, ld in awake if ld is not None]
        if awake:
            awake.sort(key=lambda t: t[1])
            chosen = awake[0][0]
            if chosen.id != candidates[0].id:
                log.info("[placement] load-aware: class=%s -> %s (awake, load=%s) "
                         "instead of registry-first %s",
                         model_class, chosen.id, awake[0][1], candidates[0].id)
            return chosen

        # None awake anywhere → cold-load the model whose emptiest allowed
        # healthy node has the most free headroom.
        def best_headroom(m: ModelSpec) -> float:
            hr = None
            for node in self._candidate_nodes(m):
                if not self.fleet.node_status(node.id).healthy:
                    continue
                free = self._free_after_awake(node)
                if hr is None or free > hr:
                    hr = free
            return hr if hr is not None else -1.0

        return max(candidates, key=best_headroom)

    def place(
        self,
        *,
        model_class: str,
        requested_model: Optional[str] = None,
        priority: int = 5,
    ) -> Placement:
        """Decide how to place a model that can serve the given class.

        This is pure logic over a fleet snapshot — no I/O. The caller (lifecycle
        manager) executes the actions and updates fleet state accordingly.
        """
        model = self.choose_model(model_class=model_class, requested_model=requested_model)
        if model is None:
            return Placement(action=PlacementAction.DEFER,
                             priority=priority,
                             reason=f"no model registered for class={model_class!r}")

        # TP=2+ uses a different placement path.
        if model.tensor_parallel_size > 1:
            p = self._place_multinode(model, priority=priority)
        else:
            p = self._place_singlenode(model, priority=priority)
        p.priority = priority
        return p

    # ── Single-node placement ────────────────────────────────────

    def _place_singlenode(self, model: ModelSpec, *, priority: int) -> Placement:
        candidate_nodes = self._candidate_nodes(model)
        if not candidate_nodes:
            return Placement(action=PlacementAction.DEFER,
                             reason=f"no node allowed for model={model.id!r}")
        # Distinguish "no healthy node" from "no capacity" up-front for
        # better diagnostics and to avoid misleading "preempt"-flavoured
        # messages when the real issue is unreachable node-agents.
        healthy = [n for n in candidate_nodes if self.fleet.node_status(n.id).healthy]
        if not healthy:
            return Placement(
                action=PlacementAction.DEFER,
                reason=(
                    f"no healthy node for model={model.id!r} — "
                    f"node-agents unreachable or pynvml polling failed"
                ),
            )

        # 1. Already AWAKE somewhere → dispatch to the lowest-loaded replica,
        # subject to the in-flight cap. If every awake replica is already at
        # the cap we DEFER and the worker retries after its poll interval
        # rather than piling more requests onto a saturated model.
        max_inflight = self.max_in_flight_per_model
        awake_candidates = []
        for node in candidate_nodes:
            mon = self.fleet.model_status(model.id, node.id)
            if mon.state == ModelState.AWAKE and self.fleet.node_status(node.id).healthy:
                awake_candidates.append((node, getattr(mon, "in_flight", 0) or 0))
        if awake_candidates:
            awake_candidates.sort(key=lambda t: t[1])  # lowest in_flight first
            chosen_node, chosen_inflight = awake_candidates[0]
            if chosen_inflight < max_inflight:
                return Placement(
                    action=PlacementAction.DISPATCH,
                    model=model, node=chosen_node,
                    reason=f"already awake (in_flight={chosen_inflight}/{max_inflight})",
                )
            return Placement(
                action=PlacementAction.DEFER,
                priority=priority,
                reason=(f"awake but in_flight cap reached "
                        f"({chosen_inflight}/{max_inflight}) for model={model.id!r}"),
            )

        # 2. SLEEPING somewhere with capacity → wake.
        for node in candidate_nodes:
            mon = self.fleet.model_status(model.id, node.id)
            if mon.state != ModelState.SLEEPING:
                continue
            if not self.fleet.node_status(node.id).healthy:
                continue
            if self._fits(node, model, ignore=[(model.id, node.id)]):
                return Placement(
                    action=PlacementAction.WAKE,
                    model=model, node=node,
                    reason="sleeping, capacity ok",
                )

        # 3. COLD load on the emptiest healthy candidate with capacity.
        sized_nodes = [
            (node, self._free_after_awake(node))
            for node in candidate_nodes
            if self.fleet.node_status(node.id).healthy and self._fits(node, model)
        ]
        if sized_nodes:
            node, _ = max(sized_nodes, key=lambda t: t[1])
            return Placement(
                action=PlacementAction.COLD_LOAD,
                model=model, node=node,
                reason="cold load, capacity ok",
            )

        # 4. Try evicting sleeping models on a healthy node.
        for node in candidate_nodes:
            if not self.fleet.node_status(node.id).healthy:
                continue
            evictees = self._plan_eviction(node, model)
            if evictees is not None:
                return Placement(
                    action=PlacementAction.EVICT_AND_GO,
                    model=model, node=node,
                    evict=evictees,
                    reason=f"evict {len(evictees)} sleeping to fit",
                )

        # 5. Try priority preemption — sleep AWAKE managed models AND
        # preemptable registered services whose owner_priority is at
        # least PREEMPT_GAP worse than this request.
        for node in candidate_nodes:
            if not self.fleet.node_status(node.id).healthy:
                continue
            preempt, preempt_reg = self._plan_preemption_combined(node, model, priority)
            if preempt is not None and (preempt or preempt_reg):
                reasons = []
                if preempt:
                    reasons.append(f"preempt {len(preempt)} awake model(s)")
                if preempt_reg:
                    reasons.append(f"sleep {len(preempt_reg)} registered service(s)")
                return Placement(
                    action=PlacementAction.PREEMPT_AND_GO,
                    model=model, node=node,
                    preempt=preempt,
                    preempt_registered=preempt_reg,
                    reason=f"{' + '.join(reasons)} (pri={priority})",
                )

        # 6. Defer — nothing we can safely move out of the way. Surface the
        # full diagnostic so the operator can see WHY (often: a registered
        # service is holding budget the placement engine can't reclaim).
        diag = self._diagnose_defer(candidate_nodes, model, priority)
        return Placement(action=PlacementAction.DEFER, reason=diag)

    def _diagnose_defer(
        self,
        candidate_nodes: list[NodeSpec],
        model: ModelSpec,
        priority: int,
    ) -> str:
        """Build a multi-line reason explaining why placement deferred.

        The operator-facing version of 'all nodes full'. Lists per-node
        budget, awake models with their priorities, and registered
        (un-preemptible) services so it's obvious whether RM can recover or
        the user needs to free something manually.
        """
        need = model.estimated_vram_gb * HEADROOM
        parts = [f"cannot place {model.id} (need {need:.1f}GB incl. headroom, pri={priority}):"]
        for node in candidate_nodes:
            ns = self.fleet.node_status(node.id)
            budget = self._budget(node)
            awake = self.fleet.awake_models_on(node.id)
            sleeping = self.fleet.sleeping_models_on(node.id)
            registered = self.fleet.registered_on(node.id)
            awake_desc = ", ".join(
                f"{m.model_id}({m.estimated_vram_gb:.0f}GB pri={owner_priority(m.model_id, m.node_id)} infl={m.in_flight})"
                for m in awake
            ) or "none"
            reg_desc = ", ".join(
                f"{s.service_id}({s.vram_gb:.0f}GB pri={s.owner_priority}"
                f"{',preemptable' if s.is_preemptable else ',accounting-only'})"
                for s in registered
            ) or "none"
            parts.append(
                f"  {node.id}: budget={budget:.1f}GB live_free={ns.free_gb:.1f}GB "
                f"healthy={ns.healthy} awake=[{awake_desc}] "
                f"sleeping={len(sleeping)} registered=[{reg_desc}]"
            )
        return "\n".join(parts)

    # ── Multi-node placement (TP=2 etc.) ─────────────────────────

    def _place_multinode(self, model: ModelSpec, *, priority: int) -> Placement:
        # Per-rank size budget. We assume even split.
        per_rank_gb = model.estimated_vram_gb / model.tensor_parallel_size
        # Candidate node set must equal exactly tensor_parallel_size healthy nodes.
        candidates = [n for n in self._candidate_nodes(model)
                      if self.fleet.node_status(n.id).healthy]
        if len(candidates) < model.tensor_parallel_size:
            return Placement(action=PlacementAction.DEFER,
                             reason=f"need {model.tensor_parallel_size} healthy nodes, have {len(candidates)}")

        # For Phase 1, just pick the first N nodes (deterministic).
        chosen = candidates[: model.tensor_parallel_size]

        # Is it already AWAKE across the chosen set?
        if all(self.fleet.model_status(model.id, n.id).state == ModelState.AWAKE for n in chosen):
            return Placement(
                action=PlacementAction.DISPATCH,
                model=model, node=chosen[0], nodes=chosen,
                reason="already awake on TP group",
            )

        # Is it sleeping on the chosen set with capacity?
        if all(self.fleet.model_status(model.id, n.id).state == ModelState.SLEEPING for n in chosen) \
           and all(self._fits_per_rank(n, per_rank_gb, ignore=[(model.id, n.id)]) for n in chosen):
            return Placement(
                action=PlacementAction.WAKE,
                model=model, node=chosen[0], nodes=chosen,
                reason="sleeping, TP group capacity ok",
            )

        # Cold load — every chosen node must fit per-rank.
        if all(self._fits_per_rank(n, per_rank_gb) for n in chosen):
            return Placement(
                action=PlacementAction.COLD_LOAD,
                model=model, node=chosen[0], nodes=chosen,
                reason="cold load TP group",
            )

        # Try eviction across the set.
        evict_plan: list[tuple[str, str]] = []
        for n in chosen:
            ev = self._plan_eviction(n, model, per_rank_gb=per_rank_gb)
            if ev is None:
                return Placement(action=PlacementAction.DEFER,
                                 reason=f"can't free room on TP rank node={n.id}")
            evict_plan.extend(ev)
        return Placement(
            action=PlacementAction.EVICT_AND_GO,
            model=model, node=chosen[0], nodes=chosen,
            evict=evict_plan,
            reason="evict for TP cold load",
        )

    # ── Helpers ──────────────────────────────────────────────────

    def _candidate_nodes(self, model: ModelSpec) -> list[NodeSpec]:
        if model.allowed_nodes:
            return [n for n in self.registry.nodes if n.id in model.allowed_nodes]
        return list(self.registry.nodes)

    def _free_after_awake(self, node: NodeSpec) -> float:
        """How much VRAM (GB) is free given current awake models, capped at safe.

        Same dual-view min as _budget — registry view AND live nvml view."""
        return self._budget(node)

    def _budget(self, node: NodeSpec, *,
                ignore: Optional[list[tuple[str, str]]] = None) -> float:
        """How much VRAM (GB) we believe is available on this node.

        Takes the *minimum* of two views:
          1. safe_vram_gb minus our awake-model accounting (registry-aware,
             also subtracts heartbeating registered services we don't
             lifecycle)
          2. live free VRAM from pynvml (truth on the ground)

        Min() means we respect both. If something outside our registry is
        eating GPU memory but heartbeating, view 1 already accounts for it.
        If something is eating GPU memory but NOT heartbeating, view 2
        catches it.

        `ignore` lets the caller pretend a specific (model, node) pair isn't
        awake — used when checking "will this model fit if we wake/re-place
        ourselves here, ignoring our own previous awake/sleeping footprint?"
        """
        ignore_set = set(ignore or [])
        used_awake = sum(
            m.estimated_vram_gb
            for m in self.fleet.all_models()
            if m.node_id == node.id and m.state == ModelState.AWAKE
            and (m.model_id, m.node_id) not in ignore_set
        )
        used_registered = self.fleet.registered_vram_on(node.id)
        registry_view = node.safe_vram_gb - used_awake - used_registered
        live_view = self.fleet.node_status(node.id).free_gb
        return max(0.0, min(registry_view, live_view))

    def _fits(self, node: NodeSpec, model: ModelSpec, *,
              ignore: Optional[list[tuple[str, str]]] = None) -> bool:
        """Will this model fit on this node right now?

        Combines the registry view (awake models we know about) with the
        live nvml view (what the GPU actually reports). Both must agree
        there's space for `estimated_vram_gb * HEADROOM`.
        """
        budget = self._budget(node, ignore=ignore)
        need = model.estimated_vram_gb * HEADROOM
        return budget >= need

    def _fits_per_rank(self, node: NodeSpec, per_rank_gb: float, *,
                       ignore: Optional[list[tuple[str, str]]] = None) -> bool:
        return self._budget(node, ignore=ignore) >= per_rank_gb * HEADROOM

    def _plan_eviction(
        self,
        node: NodeSpec,
        model: ModelSpec,
        *,
        per_rank_gb: Optional[float] = None,
    ) -> Optional[list[tuple[str, str]]]:
        """Find a set of SLEEPING models on `node` that, if evicted, free
        enough VRAM-floor to admit `model`. Returns None if impossible."""
        target_gb = (per_rank_gb if per_rank_gb is not None else model.estimated_vram_gb) * HEADROOM
        free_now = self._free_after_awake(node)
        deficit = target_gb - free_now
        if deficit <= 0:
            return []  # no eviction needed (caller should have used a non-evict path, but be safe)

        sleeping = sorted(
            self.fleet.sleeping_models_on(node.id),
            key=lambda m: m.last_used_at,  # LRU first
        )
        # Each sleeping model frees SLEEPING_FLOOR_GB on eviction (cold = process killed).
        chosen: list[tuple[str, str]] = []
        freed = 0.0
        for m in sleeping:
            chosen.append((m.model_id, m.node_id))
            freed += SLEEPING_FLOOR_GB
            if freed >= deficit:
                return chosen
        return None  # not enough sleeping models to cover the deficit

    def _plan_preemption(
        self,
        node: NodeSpec,
        model: ModelSpec,
        priority: int,
    ) -> Optional[list[tuple[str, str]]]:
        """Find awake managed models we can put to sleep to admit `model`
        at `priority`. See _plan_preemption_combined for the full picture
        including registered services."""
        target_gb = model.estimated_vram_gb * HEADROOM
        free_now = self._free_after_awake(node)
        deficit = target_gb - free_now
        if deficit <= 0:
            return []
        awake = self.fleet.awake_models_on(node.id)
        eligible = [
            m for m in awake
            if m.in_flight == 0
            and owner_priority(m.model_id, m.node_id) >= priority + PREEMPT_GAP
        ]
        # Worst priority first — sleep the least important models first.
        eligible.sort(key=lambda m: (-owner_priority(m.model_id, m.node_id), m.last_used_at))
        chosen: list[tuple[str, str]] = []
        freed = 0.0
        for m in eligible:
            chosen.append((m.model_id, m.node_id))
            freed += m.estimated_vram_gb
            if freed >= deficit:
                return chosen
        return None

    def _plan_preemption_combined(
        self,
        node: NodeSpec,
        model: ModelSpec,
        priority: int,
    ) -> tuple[Optional[list[tuple[str, str]]], list[tuple[str, str, float]]]:
        """Plan a preemption that may sleep awake managed models AND/OR
        registered services to free enough VRAM.

        Returns (managed_to_sleep, registered_to_sleep). managed_to_sleep
        is None if planning failed (signal to caller to skip this node).
        Empty lists for both mean "no preemption needed" — already fits.

        Strategy: try cheap preemptions first.
          1. Awake managed models with in_flight=0 (sleep is free / instant)
          2. Preemptable registered services (POST /sleep — may need a
             cold reload later, but only when work is queued for them)
        """
        target_gb = model.estimated_vram_gb * HEADROOM
        free_now = self._free_after_awake(node)
        deficit = target_gb - free_now
        if deficit <= 0:
            return [], []

        # ── Step 1: managed models ───────────────────────────────
        awake = self.fleet.awake_models_on(node.id)
        eligible_managed = [
            m for m in awake
            if m.in_flight == 0
            and owner_priority(m.model_id, m.node_id) >= priority + PREEMPT_GAP
        ]
        # Worst priority first — sleep the least important models first.
        eligible_managed.sort(key=lambda m: (-owner_priority(m.model_id, m.node_id), m.last_used_at))
        chosen_managed: list[tuple[str, str]] = []
        freed = 0.0
        for m in eligible_managed:
            chosen_managed.append((m.model_id, m.node_id))
            freed += m.estimated_vram_gb
            if freed >= deficit:
                return chosen_managed, []

        # ── Step 2: registered services ──────────────────────────
        # Anything still owed gets sourced from preemptable registered
        # services whose owner_priority is at least PREEMPT_GAP worse.
        registered = self.fleet.registered_on(node.id)
        eligible_reg = [
            s for s in registered
            if s.is_preemptable
            and s.owner_priority >= priority + PREEMPT_GAP
            and s.in_flight == 0
        ]
        # Worst priority first, then largest VRAM (frees most per call).
        eligible_reg.sort(key=lambda s: (-s.owner_priority, -s.vram_gb))
        chosen_reg: list[tuple[str, str, float]] = []
        for s in eligible_reg:
            chosen_reg.append((s.service_id, s.control_url, s.vram_gb))
            freed += s.vram_gb
            if freed >= deficit:
                return chosen_managed, chosen_reg

        # Couldn't free enough even combining both. Signal failure.
        return None, []
