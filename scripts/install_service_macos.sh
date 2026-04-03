#!/usr/bin/env bash
# Umberto Indexing Worker — macOS launchd Agent Installer
#
# Installs the worker as a per-user LaunchAgent so it starts automatically
# on login and restarts on crash — no root required.
#
# Usage:
#   bash scripts/install_service_macos.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Detect Python executable (prefer venv)
if [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
    PYTHON="${PROJECT_ROOT}/.venv/bin/python"
else
    PYTHON="$(command -v python3 || command -v python)"
fi

LAUNCH_AGENTS_DIR="${HOME}/Library/LaunchAgents"
PLIST_DEST="${LAUNCH_AGENTS_DIR}/com.umberto.indexer.plist"
LOG_FILE="${HOME}/Library/Logs/umberto_worker.log"
LABEL="com.umberto.indexer"

echo "Installing Umberto Indexing Worker as a launchd user agent..."
echo "  Project root : ${PROJECT_ROOT}"
echo "  Python       : ${PYTHON}"
echo "  Plist        : ${PLIST_DEST}"
echo "  Log          : ${LOG_FILE}"
echo ""

mkdir -p "${LAUNCH_AGENTS_DIR}"
mkdir -p "${HOME}/Library/Logs"

# Write the plist with resolved absolute paths
cat > "${PLIST_DEST}" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
    "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>${LABEL}</string>
    <key>ProgramArguments</key>
    <array>
        <string>${PYTHON}</string>
        <string>-m</string>
        <string>src.worker.indexing_worker</string>
    </array>
    <key>WorkingDirectory</key>
    <string>${PROJECT_ROOT}</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>PYTHONPATH</key>
        <string>${PROJECT_ROOT}</string>
    </dict>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>${LOG_FILE}</string>
    <key>StandardErrorPath</key>
    <string>${LOG_FILE}</string>
    <key>ThrottleInterval</key>
    <integer>10</integer>
</dict>
</plist>
EOF

# Unload first if already loaded (ignore errors)
launchctl unload "${PLIST_DEST}" 2>/dev/null || true
launchctl load "${PLIST_DEST}"

echo ""
echo "Agent installed and started."
echo "  Status : launchctl list | grep umberto"
echo "  Logs   : tail -f ${LOG_FILE}"
echo "  Stop   : launchctl unload ${PLIST_DEST}"
echo "  Remove : launchctl unload ${PLIST_DEST} && rm ${PLIST_DEST}"
