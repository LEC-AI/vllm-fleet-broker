#!/usr/bin/env bash
# Install vllm-fleet-broker-agent as a systemd service.
# Run as root: sudo ./install.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_DIR=/opt/vllm-fleet-broker-agent
SERVICE_USER="${SERVICE_USER:-$(stat -c '%U' "$REPO_DIR")}"
SERVICE_GROUP="$(id -gn "$SERVICE_USER")"

if [[ $EUID -ne 0 ]]; then
  echo "Must run as root (use sudo)" >&2
  exit 1
fi

echo "Installing vllm-fleet-broker-agent for user=$SERVICE_USER group=$SERVICE_GROUP"

# 1. Venv
if [[ ! -d "$INSTALL_DIR" ]]; then
  python3 -m venv "$INSTALL_DIR"
fi
"$INSTALL_DIR/bin/pip" install --upgrade pip
"$INSTALL_DIR/bin/pip" install -r "$REPO_DIR/requirements.txt"

# 2. App code
rsync -a --delete \
  --exclude '__pycache__' \
  "$REPO_DIR/app/" "$INSTALL_DIR/app/"

chown -R "$SERVICE_USER:$SERVICE_GROUP" "$INSTALL_DIR"

# 3. Systemd unit
sed "s/^User=.*/User=$SERVICE_USER/; s/^Group=.*/Group=$SERVICE_GROUP/" \
  "$REPO_DIR/vllm-fleet-broker-agent.service" \
  > /etc/systemd/system/vllm-fleet-broker-agent.service

# 4. Sudoers (narrow rights to control vllm-*.service only)
install -m 0440 "$REPO_DIR/sudoers.d/vllm-fleet-broker-agent" /etc/sudoers.d/vllm-fleet-broker-agent
visudo -c -f /etc/sudoers.d/vllm-fleet-broker-agent >/dev/null

# 5. Reload + enable + start
systemctl daemon-reload
systemctl enable --now vllm-fleet-broker-agent.service

echo
echo "Installed. Verifying..."
sleep 2
systemctl --no-pager --lines=5 status vllm-fleet-broker-agent.service || true
echo
echo "Smoke test:"
curl -sf http://localhost:18791/health && echo " ← /health OK"
echo "Try: curl -s http://localhost:18791/gpu | jq"
