# ============================================================
# VaidyaNetra Comparator Service -- Multi-stage Docker build
# ============================================================
# Stage 1: Build dependencies in a full Python image.
# Stage 2: Copy into a slim runtime image with a non-root user.
# ============================================================

# -- Stage 1: Builder ------------------------------------------------
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build-time system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc libpq-dev && \
    rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY services/comparator/requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# -- Stage 2: Runtime ------------------------------------------------
FROM python:3.11-slim AS runtime

LABEL maintainer="VaidyaNetra Team <team@vaidyanetra.in>"
LABEL description="Comparator service for medical document diff and comparison"

# Install runtime system dependencies only
RUN apt-get update && \
    apt-get install -y --no-install-recommends libpq5 curl && \
    rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder
COPY --from=builder /install /usr/local

# Create non-root user
RUN groupadd --gid 1000 vaidya && \
    useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash vaidya

# Application directory
WORKDIR /app

# Copy the vaidyanetra package (root init + common + this service)
COPY __init__.py ./vaidyanetra/__init__.py
COPY common/ ./vaidyanetra/common/
COPY services/__init__.py ./vaidyanetra/services/__init__.py
COPY services/comparator/ ./vaidyanetra/services/comparator/

# Switch to non-root user
USER vaidya

# Expose the default service port
EXPOSE 8004

# Health check -- polls the /health endpoint every 30 seconds
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl --fail http://localhost:8004/health || exit 1

# Run the application via Uvicorn
CMD ["uvicorn", \
     "vaidyanetra.services.comparator.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8004", \
     "--workers", "2", \
     "--log-level", "info", \
     "--access-log"]
