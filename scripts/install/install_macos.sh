#!/usr/bin/env bash
# Umberto one-shot installer for macOS.
#
# Installs: Homebrew, Python 3.11, Docker Desktop (or OrbStack), Qdrant,
# the indexing worker LaunchAgent, and the Streamlit UI.
#
# Safe to re-run — every step is idempotent.
#
# Usage:
#   bash scripts/install/install_macos.sh [--qdrant-port PORT] [--skip-gpu-note]

set -euo pipefail

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

QDRANT_PORT=6333
SKIP_GPU_NOTE=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --qdrant-port) QDRANT_PORT="$2"; shift 2 ;;
        --skip-gpu-note) SKIP_GPU_NOTE=true; shift ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# If we are inside an existing checkout, use it; otherwise use the parent of
# the install/ directory (i.e. the repo root when running from scripts/install/).
if [[ -f "$SCRIPT_DIR/../../src/config.py" ]]; then
    PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
else
    echo "ERROR: Cannot locate project root (src/config.py not found)." >&2
    echo "Run this script from inside the Umberto repository." >&2
    exit 1
fi

VENV_PYTHON="$PROJECT_ROOT/.venv/bin/python"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

step()  { echo ""; echo "--- $* ---"; }
ok()    { echo "  OK  $*"; }
warn()  { echo "  WARN $*"; }
fail()  { echo "  FAIL $*" >&2; exit 1; }

wait_for_docker() {
    local max=120 elapsed=0
    echo "  Waiting for Docker daemon..."
    while [[ $elapsed -lt $max ]]; do
        if docker info &>/dev/null; then ok "Docker daemon is running."; return; fi
        sleep 5; elapsed=$((elapsed + 5))
        echo "  Still waiting... ($elapsed/${max}s)"
    done
    fail "Docker did not start within ${max}s. Open Docker Desktop manually, then re-run."
}

# ---------------------------------------------------------------------------
# Step 1: Homebrew
# ---------------------------------------------------------------------------

step "Homebrew"
if command -v brew &>/dev/null; then
    ok "Homebrew already installed."
else
    echo "  Installing Homebrew..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    # Apple Silicon: Homebrew lives at /opt/homebrew, not /usr/local
    if [[ -f /opt/homebrew/bin/brew ]]; then
        eval "$(/opt/homebrew/bin/brew shellenv)"
        # Persist for future shells
        echo 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> "$HOME/.zprofile"
    fi
    ok "Homebrew installed."
fi

# ---------------------------------------------------------------------------
# Step 2: Python 3.11
# ---------------------------------------------------------------------------

step "Python 3.11"
if command -v python3.11 &>/dev/null; then
    ok "Python 3.11 already present."
else
    echo "  Installing Python 3.11 via Homebrew..."
    brew install python@3.11
    ok "Python 3.11 installed."
fi
PYTHON="$(command -v python3.11)"

# ---------------------------------------------------------------------------
# Step 3: Docker Desktop (or OrbStack)
# ---------------------------------------------------------------------------

step "Docker"
if command -v docker &>/dev/null; then
    ok "Docker already installed."
elif command -v orbstack &>/dev/null; then
    ok "OrbStack detected — skipping Docker Desktop install."
else
    echo "  Installing Docker Desktop via Homebrew..."
    brew install --cask docker
    ok "Docker Desktop installed."
    echo "  Opening Docker Desktop so you can accept the license..."
    open /Applications/Docker.app
fi

wait_for_docker

# ---------------------------------------------------------------------------
# Step 4: Pull Qdrant image + start container
# ---------------------------------------------------------------------------

step "Qdrant container"

# Port collision check (skip if our own container is already on that port)
if ! docker ps --filter "name=^umberto-qdrant$" --format '{{.Names}}' | grep -q '^umberto-qdrant$'; then
    if lsof -iTCP:"$QDRANT_PORT" -sTCP:LISTEN &>/dev/null; then
        fail "Port $QDRANT_PORT is already in use. Pass --qdrant-port <port> to use a different port."
    fi
fi

echo "  Pulling qdrant/qdrant:v1.16.3..."
docker pull qdrant/qdrant:v1.16.3

if docker ps -a --filter "name=^umberto-qdrant$" --format '{{.Names}}' | grep -q '^umberto-qdrant$'; then
    if docker ps --filter "name=^umberto-qdrant$" --format '{{.Names}}' | grep -q '^umberto-qdrant$'; then
        ok "Container already running."
    else
        echo "  Starting existing container..."
        docker start umberto-qdrant
        ok "Container started."
    fi
else
    docker run -d \
        --name umberto-qdrant \
        -p "${QDRANT_PORT}:6333" \
        -v umberto-qdrant-storage:/qdrant/storage \
        --restart always \
        qdrant/qdrant:v1.16.3 >/dev/null
    ok "Qdrant container created and started on port $QDRANT_PORT."
fi

# ---------------------------------------------------------------------------
# Step 5: Virtual environment + dependencies
# ---------------------------------------------------------------------------

step "Python virtual environment"
if [[ ! -x "$VENV_PYTHON" ]]; then
    echo "  Creating .venv..."
    "$PYTHON" -m venv "$PROJECT_ROOT/.venv"
else
    ok ".venv already exists."
fi

echo "  Installing requirements..."
"$PROJECT_ROOT/.venv/bin/pip" install --upgrade pip --quiet
"$PROJECT_ROOT/.venv/bin/pip" install -r "$PROJECT_ROOT/requirements.txt"
ok "Dependencies installed."

if [[ "$SKIP_GPU_NOTE" == false ]]; then
    echo ""
    echo "  NOTE: torch was installed from PyPI (CPU-only build)." >&2
    echo "  For GPU acceleration, reinstall torch with your CUDA index URL." >&2
fi

# ---------------------------------------------------------------------------
# Step 6: Data directory + migration
# ---------------------------------------------------------------------------

step "Data directory"
APP_DATA_DIR="$(cd "$PROJECT_ROOT" && "$VENV_PYTHON" -c 'from src.config import APP_DATA_DIR; print(APP_DATA_DIR)')"
echo "  APP_DATA_DIR = $APP_DATA_DIR"
mkdir -p "$APP_DATA_DIR"
ok "Data directory ready."

if [[ -d "$PROJECT_ROOT/data" ]]; then
    echo "  Old ./data/ found — running migration..."
    (cd "$PROJECT_ROOT" && "$VENV_PYTHON" scripts/migrate_data_dir.py --confirm)
fi

# ---------------------------------------------------------------------------
# Step 7: Indexing worker LaunchAgent
# ---------------------------------------------------------------------------

step "Indexing worker LaunchAgent"
# Delegate to the existing install script; update ProgramArguments to use -m form
LAUNCH_AGENTS_DIR="$HOME/Library/LaunchAgents"
PLIST_DEST="$LAUNCH_AGENTS_DIR/com.umberto.indexer.plist"
LOG_FILE="$HOME/Library/Logs/umberto_worker.log"
LABEL="com.umberto.indexer"

mkdir -p "$LAUNCH_AGENTS_DIR" "$HOME/Library/Logs"

cat > "$PLIST_DEST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
    "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>${LABEL}</string>
    <key>ProgramArguments</key>
    <array>
        <string>${VENV_PYTHON}</string>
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

launchctl unload "$PLIST_DEST" 2>/dev/null || true
launchctl load "$PLIST_DEST"
ok "LaunchAgent installed and started."

# ---------------------------------------------------------------------------
# Step 8: Streamlit startup LaunchAgent
# ---------------------------------------------------------------------------

step "Streamlit startup LaunchAgent"
STREAMLIT_PLIST="$LAUNCH_AGENTS_DIR/com.umberto.streamlit.plist"
STREAMLIT_LOG="$HOME/Library/Logs/umberto_streamlit.log"

cat > "$STREAMLIT_PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
    "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.umberto.streamlit</string>
    <key>ProgramArguments</key>
    <array>
        <string>${VENV_PYTHON}</string>
        <string>-m</string>
        <string>streamlit</string>
        <string>run</string>
        <string>${PROJECT_ROOT}/src/gui/streamlit_app.py</string>
        <string>--server.port</string>
        <string>8501</string>
        <string>--server.address</string>
        <string>127.0.0.1</string>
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
    <string>${STREAMLIT_LOG}</string>
    <key>StandardErrorPath</key>
    <string>${STREAMLIT_LOG}</string>
    <key>ThrottleInterval</key>
    <integer>10</integer>
</dict>
</plist>
EOF

launchctl unload "$STREAMLIT_PLIST" 2>/dev/null || true
launchctl load "$STREAMLIT_PLIST"
ok "Streamlit LaunchAgent installed and started."

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------

echo ""
echo "========================================"
echo " Umberto installed successfully!"
echo "========================================"
echo ""
echo " Web UI  : http://localhost:8501"
echo " Worker  : launchctl list | grep umberto"
echo " Logs    : tail -f $HOME/Library/Logs/umberto_worker.log"
echo "           tail -f $HOME/Library/Logs/umberto_streamlit.log"
echo ""
echo " Opening browser in 5 seconds..."
sleep 5
open http://localhost:8501
