# APEX Cloud Intelligence Server — Production CPU-Efficient Linux Container
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    APEX_ROOT=/app \
    APEX_OPERATING_MODE=INTELLIGENCE \
    APEX_CLOUD_POLL_SECONDS=300 \
    PORT=8787

WORKDIR /app

# Install minimal system libs required by LightGBM / OpenMP / curl healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch wheel first to keep image lean, then remaining cloud requirements
COPY requirements-cloud.txt /app/requirements-cloud.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install --no-cache-dir -r /app/requirements-cloud.txt

# Copy APEX source, configs, pre-trained champion + v2 meta models, and seed processed data
COPY pyproject.toml README.md /app/
COPY config/ /app/config/
COPY src/ /app/src/
COPY models/ /app/models/
COPY data/processed/ /app/data/processed/
COPY reports/ /app/reports/

RUN mkdir -p /app/logs /app/data && \
    adduser --disabled-password --gecos "" apex && \
    chown -R apex:apex /app

USER apex
EXPOSE 8787

HEALTHCHECK --interval=30s --timeout=8s --start-period=20s --retries=3 \
    CMD curl -f http://127.0.0.1:${PORT}/api/v1/cloud/health || exit 1

CMD ["sh", "-c", "uvicorn apex.cloud.app:app --host 0.0.0.0 --port ${PORT:-8787} --workers 1"]
