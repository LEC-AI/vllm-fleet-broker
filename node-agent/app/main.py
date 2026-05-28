"""
vllm-fleet-broker-agent — per-node adapter over pynvml + systemctl + vLLM admin API.

Runs as a systemd unit on each DGX Spark. The resource-manager calls into
this HTTP API to inspect GPU state and drive vLLM service lifecycle on
the corresponding host.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import socket
import subprocess
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pynvml
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

# ── Config ────────────────────────────────────────────────────────

NODE_NAME       = os.environ.get("NODE_NAME") or socket.gethostname()
PORT            = int(os.environ.get("PORT", "18791"))
LOG_LEVEL       = os.environ.get("LOG_LEVEL", "INFO")
# vLLM services on this host are discovered by this regex against `systemctl list-units`.
SERVICE_PATTERN = re.compile(os.environ.get("SERVICE_PATTERN", r"^vllm-[a-z0-9-]+\.service$"))
# Strict guard for any name we will pass to systemctl. NEVER relax this.
SAFE_NAME       = re.compile(r"^vllm-[a-z0-9-]+\.service$")
# The vLLM admin port is read from the unit's env file; fallback map below.
VLLM_HTTP_TIMEOUT = float(os.environ.get("VLLM_HTTP_TIMEOUT", "30.0"))

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format="%(asctime)s  %(name)-24s  %(levelname)-5s  %(message)s",
)
log = logging.getLogger("vllm_fleet_broker.node_agent")


# ── pynvml wrapper ────────────────────────────────────────────────

_nvml_initialized = False


def _nvml() -> None:
    global _nvml_initialized
    if not _nvml_initialized:
        pynvml.nvmlInit()
        _nvml_initialized = True


def _proc_meminfo() -> dict[str, int]:
    """Parse /proc/meminfo. Returns dict in KiB."""
    out: dict[str, int] = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if ":" not in line:
                    continue
                key, val = line.split(":", 1)
                tokens = val.strip().split()
                if tokens and tokens[0].isdigit():
                    out[key] = int(tokens[0])
    except Exception as e:
        log.warning("[gpu] meminfo read failed: %s", e)
    return out


def gpu_snapshot() -> list[dict[str, Any]]:
    """One entry per device. Memory in MiB to match nvidia-smi.

    On unified-memory architectures (GB10 DGX Spark), nvml's memory APIs
    return 'Not Supported' because there is no separate VRAM — the GPU
    shares system DRAM with the CPU. In that case we fall back to
    /proc/meminfo and report system memory as the GPU's memory.
    """
    _nvml()
    devices = []
    meminfo: dict[str, int] = {}  # lazily filled if any device needs the fallback
    for idx in range(pynvml.nvmlDeviceGetCount()):
        h = pynvml.nvmlDeviceGetHandleByIndex(idx)
        try:
            name = pynvml.nvmlDeviceGetName(h)
            if isinstance(name, bytes):
                name = name.decode()
        except Exception as e:
            log.warning("[gpu] device %d name query failed: %s", idx, e)
            devices.append({"index": idx, "error": str(e)})
            continue

        # GPU utilisation works on GB10 even when memory query doesn't.
        gpu_util = 0
        mem_util = 0
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            gpu_util = util.gpu
            mem_util = util.memory
        except Exception:
            pass

        total_mib = used_mib = free_mib = None
        memory_source = "nvml"
        try:
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            total_mib = mem.total // (1024 * 1024)
            used_mib  = mem.used  // (1024 * 1024)
            free_mib  = mem.free  // (1024 * 1024)
        except pynvml.NVMLError as e:
            # GB10 / Grace-Blackwell unified memory: read /proc/meminfo instead.
            log.info("[gpu] nvml memory query NOT_SUPPORTED for device %d (%s) — using /proc/meminfo", idx, name)
            if not meminfo:
                meminfo = _proc_meminfo()
            total_kib = meminfo.get("MemTotal", 0)
            # MemAvailable accounts for reclaimable caches — closer to "really free".
            free_kib = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
            total_mib = total_kib // 1024
            free_mib  = free_kib // 1024
            used_mib  = max(0, total_mib - free_mib)
            memory_source = "proc_meminfo"

        devices.append({
            "index": idx,
            "name": name,
            "total_mib": total_mib,
            "used_mib":  used_mib,
            "free_mib":  free_mib,
            "gpu_util_pct": gpu_util,
            "mem_util_pct": mem_util,
            "memory_source": memory_source,
        })
    return devices


# ── systemctl wrapper ─────────────────────────────────────────────

def _validate_name(name: str) -> str:
    """Reject any name that does not match the strict vllm-*.service pattern."""
    if not SAFE_NAME.match(name):
        raise HTTPException(400, f"refused unsafe service name: {name!r}")
    return name


def _run_systemctl(args: list[str], timeout: float = 30.0) -> tuple[int, str, str]:
    """Run `sudo systemctl <args>` with hard timeout. Returns (rc, stdout, stderr)."""
    cmd = ["sudo", "-n", "systemctl", *args]
    log.info("[systemctl] %s", " ".join(cmd))
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(504, f"systemctl timeout after {timeout}s: {' '.join(args)}")
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def list_services() -> list[dict[str, Any]]:
    """List all vllm-*.service units known to systemd (loaded or not)."""
    rc, out, err = _run_systemctl(
        ["list-unit-files", "--type=service", "--no-legend", "--no-pager", "vllm-*.service"],
        timeout=10,
    )
    if rc != 0:
        # list-unit-files prints to stderr on no match; tolerate that.
        log.warning("[systemctl] list-unit-files rc=%d stderr=%s", rc, err)
    units: list[dict[str, Any]] = []
    for line in out.splitlines():
        # Format: "<name> <enabled|disabled|static|…> <preset>"
        parts = line.split()
        if not parts:
            continue
        name = parts[0]
        if not SERVICE_PATTERN.match(name):
            continue
        enabled = parts[1] if len(parts) > 1 else "?"

        # Active state requires a second call (cheap).
        rc2, active_state, _ = _run_systemctl(["is-active", name], timeout=5)
        units.append({
            "name": name,
            "enabled": enabled,
            "active": active_state if rc2 == 0 else "inactive",
        })
    return units


# ── vLLM admin client ─────────────────────────────────────────────

# Maps service name → port. Populated lazily by reading
# /etc/systemd/system/<name>.d/*.conf and /etc/<name>.env if present.
_PORT_CACHE: dict[str, int] = {}


def _service_port(name: str) -> int:
    """Resolve the vLLM HTTP port for a given systemd service name."""
    if name in _PORT_CACHE:
        return _PORT_CACHE[name]
    # Convention: port defined in /etc/vllm-fleet-broker/<short>.env as VLLM_PORT.
    short = name.removeprefix("vllm-").removesuffix(".service")
    env_path = f"/etc/vllm-fleet-broker/{short}.env"
    if os.path.exists(env_path):
        try:
            with open(env_path) as f:
                for ln in f:
                    if ln.startswith("VLLM_PORT="):
                        port = int(ln.split("=", 1)[1].strip())
                        _PORT_CACHE[name] = port
                        return port
        except Exception as e:
            log.warning("[port] reading %s failed: %s", env_path, e)
    # Hard-coded fallback for the original chat vllm.service which uses 8000.
    if short == "chat-lg" or name == "vllm.service":
        _PORT_CACHE[name] = 8000
        return 8000
    # New extract service uses 8001 by convention.
    if short == "extract":
        _PORT_CACHE[name] = 8001
        return 8001
    raise HTTPException(500, f"no port mapping known for {name}")


async def _vllm_get(name: str, path: str) -> dict[str, Any]:
    port = _service_port(name)
    url = f"http://127.0.0.1:{port}{path}"
    async with httpx.AsyncClient(timeout=VLLM_HTTP_TIMEOUT) as c:
        r = await c.get(url)
    if r.status_code != 200:
        raise HTTPException(502, f"vLLM {url} → {r.status_code}: {r.text[:200]}")
    try:
        return r.json()
    except Exception:
        return {"raw": r.text}


async def _vllm_post(name: str, path: str, params: dict | None = None) -> dict[str, Any]:
    port = _service_port(name)
    url = f"http://127.0.0.1:{port}{path}"
    async with httpx.AsyncClient(timeout=VLLM_HTTP_TIMEOUT) as c:
        r = await c.post(url, params=params or {})
    if r.status_code >= 300:
        raise HTTPException(502, f"vLLM {url} → {r.status_code}: {r.text[:200]}")
    try:
        return r.json() if r.content else {"ok": True}
    except Exception:
        return {"ok": True, "raw": r.text}


# ── FastAPI app ───────────────────────────────────────────────────

class GpuOut(BaseModel):
    node: str
    devices: list[dict[str, Any]]


class ServiceOut(BaseModel):
    name: str
    enabled: str
    active: str
    is_sleeping: bool | None = None
    port: int | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    log.info("vllm-fleet-broker-agent starting node=%s port=%d", NODE_NAME, PORT)
    try:
        _nvml()
        n = pynvml.nvmlDeviceGetCount()
        log.info("nvml ok, %d device(s) visible", n)
    except Exception as e:
        log.error("nvml init failed: %s", e)
    yield
    log.info("vllm-fleet-broker-agent stopping")


app = FastAPI(
    title="vllm-fleet-broker-agent",
    description="Per-node adapter over pynvml + systemctl + vLLM admin endpoints",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "node": NODE_NAME}


@app.get("/gpu", response_model=GpuOut)
async def gpu() -> dict[str, Any]:
    return {"node": NODE_NAME, "devices": gpu_snapshot()}


@app.get("/services")
async def services() -> dict[str, Any]:
    return {"node": NODE_NAME, "services": list_services()}


@app.get("/services/{name}")
async def service_detail(name: str) -> dict[str, Any]:
    _validate_name(name)
    rc, active, _ = _run_systemctl(["is-active", name], timeout=5)
    out: dict[str, Any] = {
        "node": NODE_NAME,
        "name": name,
        "active": active if rc == 0 else "inactive",
    }
    try:
        out["port"] = _service_port(name)
    except HTTPException:
        out["port"] = None

    if out.get("port") and out["active"] == "active":
        try:
            slp = await _vllm_get(name, "/is_sleeping")
            out["is_sleeping"] = bool(slp.get("is_sleeping"))
        except Exception as e:
            log.warning("[detail] is_sleeping query failed for %s: %s", name, e)
            out["is_sleeping"] = None
    else:
        out["is_sleeping"] = None
    return out


@app.post("/services/{name}/start")
async def service_start(name: str) -> dict[str, Any]:
    _validate_name(name)
    rc, out, err = _run_systemctl(["start", name], timeout=60)
    if rc != 0:
        raise HTTPException(500, f"start failed: {err or out}")
    return {"node": NODE_NAME, "name": name, "started": True}


@app.post("/services/{name}/stop")
async def service_stop(name: str) -> dict[str, Any]:
    _validate_name(name)
    rc, out, err = _run_systemctl(["stop", name], timeout=60)
    if rc != 0:
        raise HTTPException(500, f"stop failed: {err or out}")
    return {"node": NODE_NAME, "name": name, "stopped": True}


@app.post("/services/{name}/restart")
async def service_restart(name: str) -> dict[str, Any]:
    _validate_name(name)
    rc, out, err = _run_systemctl(["restart", name], timeout=90)
    if rc != 0:
        raise HTTPException(500, f"restart failed: {err or out}")
    return {"node": NODE_NAME, "name": name, "restarted": True}


@app.post("/services/{name}/wake")
async def service_wake(name: str) -> dict[str, Any]:
    """Call vLLM POST /wake_up. No-op if already awake."""
    _validate_name(name)
    res = await _vllm_post(name, "/wake_up")
    return {"node": NODE_NAME, "name": name, "wake": res}


@app.post("/services/{name}/sleep")
async def service_sleep(
    name: str,
    level: int = Query(2, ge=1, le=2, description="Sleep level 1 (CPU-offload) or 2 (discard)"),
) -> dict[str, Any]:
    """Call vLLM POST /sleep?level=N."""
    _validate_name(name)
    res = await _vllm_post(name, "/sleep", params={"level": level})
    return {"node": NODE_NAME, "name": name, "sleep_level": level, "result": res}


@app.get("/services/{name}/is_sleeping")
async def service_is_sleeping(name: str) -> dict[str, Any]:
    _validate_name(name)
    return {"node": NODE_NAME, "name": name, **(await _vllm_get(name, "/is_sleeping"))}


def main() -> None:
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=PORT, log_level=LOG_LEVEL.lower())


if __name__ == "__main__":
    main()
