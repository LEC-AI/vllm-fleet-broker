# vllm-fleet-broker-agent

Per-node HTTP service that gives `vllm-fleet-broker` a uniform API
for inspecting GPU memory and controlling vLLM systemd units on this host.

Runs as a systemd service on **both** node-a and node-b.

## What it exposes (port 18791)

| Method | Path                              | Purpose                                                 |
|--------|-----------------------------------|---------------------------------------------------------|
| GET    | `/health`                         | liveness                                                |
| GET    | `/gpu`                            | per-device VRAM (total/used/free, MiB) via pynvml       |
| GET    | `/services`                       | list discovered `vllm-*.service` units + active state   |
| GET    | `/services/{name}`                | one service detail + `is_sleeping` from vLLM            |
| POST   | `/services/{name}/start`          | `systemctl start <name>`                                |
| POST   | `/services/{name}/stop`           | `systemctl stop <name>`                                 |
| POST   | `/services/{name}/wake`           | call `POST /wake_up` on the service's vLLM port         |
| POST   | `/services/{name}/sleep?level=2`  | call `POST /sleep?level=N` on the service's vLLM port   |

The agent does **not** hold any persistent state of its own — it's a thin
adapter over `pynvml`, `systemctl`, and the vLLM admin endpoints.

## Why a separate node-agent (not Docker)

Controlling host-side systemd units from inside a container is awkward
(needs DBus socket bind-mounts, host PID namespace, broad sudo). Running
the node-agent as a plain systemd Python service avoids all that and keeps
the privilege boundary explicit via a narrow `sudoers.d` entry.

## Install

```bash
cd /opt/vllm-fleet-broker/infrastructure/node-agent
sudo ./install.sh
```

This will:
1. Create a venv at `/opt/vllm-fleet-broker-agent/`
2. Install requirements
3. Drop the systemd unit + sudoers config
4. `systemctl enable --now vllm-fleet-broker-agent.service`

After install:

```bash
curl -s http://localhost:18791/health
curl -s http://localhost:18791/gpu | jq
curl -s http://localhost:18791/services | jq
```

## Security model

* Listens on `0.0.0.0:18791` — restrict access via the RoCE-network firewall
  (only the resource-manager from the management network should reach it).
* Sudoers entry allows only `systemctl start|stop|restart|status` for the
  prefix `vllm-*.service`. Cannot touch any other unit.
* No payload from HTTP is ever shell-interpolated — service name validated
  against a strict regex before being passed to `subprocess`.
