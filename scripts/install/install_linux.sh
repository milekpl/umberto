#!/usr/bin/env bash
# Umberto one-shot installer for Linux.
#
# Supports: Ubuntu/Debian (apt), Fedora/RHEL (dnf), Arch (pacman).
# Installs: Python 3.11, Docker Engine, Qdrant, the indexing worker as a
# systemd user unit, and the Streamlit UI.
#
# Safe to re-run — every step is idempotent.
# Does NOT require root for most steps; sudo is used only where necessary.
#
# Usage:
#   bash scripts/install/install_linux.sh [--qdrant-port PORT] [--skip-gpu-note]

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

# Docker command — use 'sudo docker' for this session if the user is not yet
# in the docker group (avoids the newgrp subshell trap).
if groups | grep -q '\bdocker\b'; then
    DOCKER="docker"
else
    DOCKER="sudo docker"
fi

wait_for_docker() {
    local max=120 elapsed=0
    echo "  Waiting for Docker daemon..."
    while [[ $elapsed -lt $max ]]; do
        if $DOCKER info &>/dev/null; then ok "Docker daemon is running."; return; fi
        sleep 5; elapsed=$((elapsed + 5))
        echo "  Still waiting... ($elapsed/${max}s)"
    done
    fail "Docker did not start within ${max}s. Check 'sudo systemctl status docker'."
}

# ---------------------------------------------------------------------------
# Step 1: Detect package manager
# ---------------------------------------------------------------------------

step "Detecting package manager"
PKG=""
if command -v apt-get &>/dev/null; then PKG="apt"
elif command -v dnf &>/dev/null;     then PKG="dnf"
elif command -v pacman &>/dev/null;  then PKG="pacman"
else fail "No supported package manager found (apt / dnf / pacman)."; fi
ok "Package manager: $PKG"

# ---------------------------------------------------------------------------
# Step 2: Python 3.11+
# ---------------------------------------------------------------------------

step "Python 3.11"
PYTHON=""

case "$PKG" in
    apt)
        if command -v python3.11 &>/dev/null; then
            ok "Python 3.11 already present."
        else
            echo "  Adding deadsnakes PPA and installing Python 3.11..."
            sudo apt-get install -y software-properties-common
            sudo add-apt-repository -y ppa:deadsnakes/ppa
            sudo apt-get update -y
            # python3.11-venv is a separate package on Ubuntu — required for venv
            sudo apt-get install -y python3.11 python3.11-venv python3.11-dev
            ok "Python 3.11 installed."
        fi
        PYTHON="$(command -v python3.11)"
        ;;
    dnf)
        if command -v python3.11 &>/dev/null; then
            ok "Python 3.11 already present."
        else
            echo "  Installing Python 3.11 via dnf..."
            sudo dnf install -y python3.11 || sudo dnf install -y python3
            ok "Python installed."
        fi
        PYTHON="$(command -v python3.11 2>/dev/null || command -v python3)"
        ;;
    pacman)
        if python3 --version 2>/dev/null | grep -q ' 3\.1[1-9]'; then
            ok "Python 3.11+ already present."
        else
            echo "  Installing Python via pacman..."
            sudo pacman -Sy --noconfirm python python-virtualenv
            ok "Python installed."
        fi
        PYTHON="$(command -v python3)"
        ;;
esac

echo "  Python: $PYTHON ($($PYTHON --version))"

# ---------------------------------------------------------------------------
# Step 3: Docker Engine
# ---------------------------------------------------------------------------

step "Docker Engine"
if command -v docker &>/dev/null; then
    ok "Docker already installed."
else
    echo "  Installing Docker Engine via official install script..."
    # Download the official script to a temp file first so it can be inspected
    # rather than piping straight from curl into sudo sh.
    curl -fsSL https://get.docker.com -o /tmp/docker-install.sh
    sudo sh /tmp/docker-install.sh
    rm -f /tmp/docker-install.sh
    sudo systemctl enable --now docker

    # Add user to docker group so future sessions work without sudo
    sudo usermod -aG docker "$USER"
    # Update DOCKER variable to use sudo for the rest of this session
    DOCKER="sudo docker"
    warn "Added $USER to the 'docker' group. Log out and back in for this to take effect."
    echo "  For the rest of this install session, docker commands will use sudo."
    ok "Docker Engine installed."
fi

wait_for_docker

# ---------------------------------------------------------------------------
# Step 4: Pull Qdrant image + start container
# ---------------------------------------------------------------------------

step "Qdrant container"

# Port collision check (skip if our container is already running on that port)
if ! $DOCKER ps --filter "name=^umberto-qdrant$" --format '{{.Names}}' | grep -q '^umberto-qdrant$'; then
    if ss -tlnp 2>/dev/null | grep -q ":$QDRANT_PORT " || \
       netstat -tlnp 2>/dev/null | grep -q ":$QDRANT_PORT "; then
        fail "Port $QDRANT_PORT is already in use. Pass --qdrant-port <port> to use a different port."
    fi
fi

echo "  Pulling qdrant/qdrant:v1.16.3..."
$DOCKER pull qdrant/qdrant:v1.16.3

if $DOCKER ps -a --filter "name=^umberto-qdrant$" --format '{{.Names}}' | grep -q '^umberto-qdrant$'; then
    if $DOCKER ps --filter "name=^umberto-qdrant$" --format '{{.Names}}' | grep -q '^umberto-qdrant$'; then
        ok "Container already running."
    else
        echo "  Starting existing container..."
        $DOCKER start umberto-qdrant
        ok "Container started."
    fi
else
    $DOCKER run -d \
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
    echo "  NOTE: torch was installed from PyPI (CPU-only build)."
    echo "  For NVIDIA GPU acceleration, run:"
    echo "    $PROJECT_ROOT/.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121"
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
# Step 7: Indexing worker — systemd user unit
# ---------------------------------------------------------------------------

step "Indexing worker (systemd user unit)"
UNIT_DIR="$HOME/.config/systemd/user"
UNIT_FILE="$UNIT_DIR/umberto-indexer.service"
mkdir -p "$UNIT_DIR"

cat > "$UNIT_FILE" <<EOF
[Unit]
Description=Umberto Indexing Worker
After=network.target

[Service]
Type=simple
WorkingDirectory=${PROJECT_ROOT}
ExecStart=${VENV_PYTHON} -m src.worker.indexing_worker
Environment=PYTHONPATH=${PROJECT_ROOT}
Restart=on-failure
RestartSec=10
StandardOutput=journal
StandardError=journal
SyslogIdentifier=umberto-indexer
TimeoutStopSec=60

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now umberto-indexer
ok "Worker unit enabled and started."

# Allow the service to start at boot even without an active login session
# (relevant for headless servers / NAS installs).
loginctl enable-linger "$USER" 2>/dev/null && \
    ok "loginctl linger enabled (service starts at boot)." || \
    warn "'loginctl enable-linger' failed — worker starts only when you log in."

# ---------------------------------------------------------------------------
# Step 8: Streamlit — systemd user unit
# ---------------------------------------------------------------------------

step "Streamlit (systemd user unit)"
STREAMLIT_UNIT="$UNIT_DIR/umberto-streamlit.service"

cat > "$STREAMLIT_UNIT" <<EOF
[Unit]
Description=Umberto Streamlit UI
After=network.target umberto-indexer.service

[Service]
Type=simple
WorkingDirectory=${PROJECT_ROOT}
ExecStart=${VENV_PYTHON} -m streamlit run ${PROJECT_ROOT}/src/gui/streamlit_app.py --server.port 8501 --server.address 127.0.0.1
Environment=PYTHONPATH=${PROJECT_ROOT}
Restart=on-failure
RestartSec=10
StandardOutput=journal
StandardError=journal
SyslogIdentifier=umberto-streamlit
TimeoutStopSec=30

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now umberto-streamlit
ok "Streamlit unit enabled and started."

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------

echo ""
echo "========================================"
echo " Umberto installed successfully!"
echo "========================================"
echo ""
echo " Web UI   : http://localhost:8501"
echo " Worker   : systemctl --user status umberto-indexer"
echo " Logs     : journalctl --user -u umberto-indexer -f"
echo "            journalctl --user -u umberto-streamlit -f"
echo ""
if [[ "$DOCKER" == "sudo docker" ]]; then
    echo " REMINDER: Log out and back in so Docker works without sudo."
    echo ""
fi
