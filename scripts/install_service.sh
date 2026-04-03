#!/usr/bin/env bash
# Umberto Indexing Worker — Linux systemd Service Installer
#
# Usage:
#   bash scripts/install_service.sh
#
# Must be run as root or with sudo.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Detect Python executable (prefer venv)
if [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
    PYTHON="${PROJECT_ROOT}/.venv/bin/python"
else
    PYTHON="$(command -v python3 || command -v python)"
fi

CURRENT_USER="${SUDO_USER:-$(whoami)}"
SERVICE_FILE="/etc/systemd/system/umberto-indexer.service"

echo "Installing Umberto Indexing Worker as a systemd service..."
echo "  Project root : ${PROJECT_ROOT}"
echo "  Python       : ${PYTHON}"
echo "  Run as user  : ${CURRENT_USER}"
echo ""

# Write the service file with resolved paths
cat > "${SERVICE_FILE}" <<EOF
[Unit]
Description=Umberto Indexing Worker
Documentation=https://github.com/umberto/umberto
After=network.target

[Service]
Type=simple
User=${CURRENT_USER}
WorkingDirectory=${PROJECT_ROOT}
ExecStart=${PYTHON} src/worker/indexing_worker.py
Restart=on-failure
RestartSec=10
StandardOutput=journal
StandardError=journal
SyslogIdentifier=umberto-indexer
TimeoutStopSec=60

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable umberto-indexer
systemctl start umberto-indexer

echo ""
echo "Service installed and started."
echo "  Status : sudo systemctl status umberto-indexer"
echo "  Logs   : journalctl -u umberto-indexer -f"
echo "  Stop   : sudo systemctl stop umberto-indexer"
echo "  Remove : sudo systemctl disable umberto-indexer && sudo rm ${SERVICE_FILE}"
