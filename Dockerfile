# NitoMatch in one image: the API serves the built web interface on port 8000.
#   docker compose --profile nvidia up -d --build   (NVIDIA GPU)
#   docker compose --profile rocm   up -d --build   (AMD GPU)
#   docker compose --profile cpu    up -d --build   (CPU only)
# The detector family is a build argument: DETECTOR=yolo (Ultralytics, AGPL-3.0, the default)
# or DETECTOR=rfdetr (RF-DETR, Apache-2.0: the image then holds nothing of Ultralytics).
#   DETECTOR=rfdetr docker compose --profile nvidia up -d --build
# PyTorch wheels bring their own GPU libraries (CUDA or ROCm): the host only needs the
# driver (NVIDIA + NVIDIA Container Toolkit on Linux, built into Docker Desktop on
# Windows; AMD + the amdgpu kernel driver, passed through as devices, no toolkit).

FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu126
ARG DETECTOR=yolo
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NITOMATCH_DATA_DIR=/app/data \
    NITOMATCH_DETECTOR=${DETECTOR}
# The FFmpeg inside OpenCV's wheel brings its own OpenSSL, which looks for the trusted
# certificates where Debian does not keep them: without this, lent https videos fail.
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates ffmpeg libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install torch torchvision --index-url ${TORCH_INDEX}
COPY backend/requirements*.txt backend/
RUN pip install -r backend/requirements-${DETECTOR}.txt \
    && if [ "${DETECTOR}" = rfdetr ]; then ! python -c "import ultralytics" 2>/dev/null; fi
COPY backend/nitobad backend/nitobad
COPY backend/nitomatch backend/nitomatch
COPY knowledge knowledge
COPY scripts/download_models.py scripts/download_models.py
COPY --from=web /web/dist frontend/dist

EXPOSE 8000
VOLUME ["/app/data", "/app/backend/models"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"
# weights are fetched on first start into the models volume (kept afterwards)
CMD ["sh", "-c", "python scripts/download_models.py --optional && cd backend && exec uvicorn nitobad.api:app --host 0.0.0.0 --port 8000"]
