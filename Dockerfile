# Umberto — multi-stage build
#
# Stage 1: install Python dependencies into a venv
# Stage 2: lean runtime image (no build tools)
#
# Build:  docker build -t umberto:latest .
# Run:    docker compose up -d   (see docker-compose.yml)

# ---------------------------------------------------------------------------
# Stage 1 — builder
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build deps (needed for some native wheels)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Create venv inside the image
RUN python -m venv /venv
ENV PATH="/venv/bin:$PATH"

# Install requirements first (layer-cached unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --upgrade pip --quiet \
 && pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# Stage 2 — runtime
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

# Runtime system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy venv from builder
COPY --from=builder /venv /venv
ENV PATH="/venv/bin:$PATH"

WORKDIR /app

# Copy application source
COPY src/ src/
COPY scripts/ scripts/

# Default data directory inside the container.
# Override with UMBERTO_DATA_DIR env var or a bind mount in docker-compose.yml.
ENV UMBERTO_DATA_DIR=/data
RUN useradd --create-home --shell /usr/sbin/nologin umberto \
    && mkdir -p /data \
    && chown -R umberto:umberto /data /app

# Run as an unprivileged user
USER umberto

# Streamlit port
EXPOSE 8501

# Default: print help. docker-compose.yml overrides this per service.
CMD ["python", "-m", "streamlit", "run", "src/gui/streamlit_app.py", \
     "--server.port", "8501", "--server.address", "0.0.0.0", "--server.headless", "true"]
