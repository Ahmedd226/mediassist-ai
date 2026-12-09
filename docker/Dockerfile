# syntax=docker/dockerfile:1

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN groupadd --gid 1000 appuser \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash appuser


FROM base AS backend

ARG PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cu132

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    unset PIP_NO_CACHE_DIR \
    && python -m pip install \
        --retries 10 \
        --timeout 120 \
        --extra-index-url "${PYTORCH_INDEX_URL}" \
        -r /app/requirements.txt

# Triton JIT (used by PyTorch 2.13 CUDA rotary ops on Linux) requires gcc + libc6-dev.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        gcc \
        libc6-dev \
    && rm -rf /var/lib/apt/lists/*

COPY backend /app/backend

RUN mkdir -p /app/models /app/data/vectorstore /app/data/processed/cv/heatmaps /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /app /home/appuser

USER appuser
ENV HF_HOME=/home/appuser/.cache/huggingface

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)" || exit 1

CMD ["python", "-m", "uvicorn", "backend.api.main:app", "--host", "0.0.0.0", "--port", "8000"]


FROM base AS frontend

RUN python -m pip install \
    streamlit==1.68.0 \
    plotly==7.2.0 \
    httpx==0.28.1 \
    pandas==3.1.2 \
    pillow==12.3.0

COPY frontend /app/frontend

RUN mkdir -p /app/data/processed \
    && chown -R appuser:appuser /app /home/appuser

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=5)" || exit 1

CMD ["python", "-m", "streamlit", "run", "frontend/app.py", "--server.address", "0.0.0.0", "--server.port", "8501", "--server.headless", "true", "--browser.gatherUsageStats", "false"]
