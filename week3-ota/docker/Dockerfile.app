# syntax=docker/dockerfile:1
# App image: only the detector's Python code (tens of KB) on top of the base image.
# BASE is pinned by digest by release/build.sh.
ARG BASE
FROM ${BASE}

WORKDIR /app
COPY edgedet/ edgedet/
COPY detect.py .

ARG APP_VERSION=dev
# Test builds only: crash | hang | slow (see detect.py). Empty for real releases.
ARG FAULT=
ENV APP_VERSION=${APP_VERSION} EDGEDET_FAULT=${FAULT} PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
LABEL org.opencontainers.image.version=${APP_VERSION} \
      org.opencontainers.image.source=https://github.com/ranjitsoma13/edge-ai-portfolio \
      org.opencontainers.image.description="Edge detector (week 3)"

USER edgedet
# Healthy = a frame was processed in the last 30 s (same rule as week 2's systemd
# watchdog). Docker only reports "unhealthy"; the update agent acts on it.
HEALTHCHECK --interval=10s --timeout=5s --start-period=90s --retries=3 \
  CMD ["/opt/venv/bin/python", "-c", "import json,sys,time; h=json.load(open('/run/edgedet/health.json')); sys.exit(0 if h.get('last_frame_at') and time.time()-h['last_frame_at'] < 30 else 1)"]
ENTRYPOINT ["/opt/venv/bin/python", "/app/detect.py"]
