# syntax=docker/dockerfile:1

FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY mlops/requirements-serve.txt mlops/requirements-train.txt ./mlops/
RUN pip install --no-cache-dir -r mlops/requirements-train.txt

COPY config ./config
COPY data ./data
COPY src ./src
COPY mlops ./mlops

# Run full MLOps pipeline + quality gate during image build (fails build if gate fails)
RUN python -m mlops.pipeline.run_pipeline


FROM python:3.11-slim AS serve

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    MLOPS_LOG_PATH=/app/mlops/logs/predictions.jsonl

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && addgroup --system mlops \
    && adduser --system --ingroup mlops mlops

COPY mlops/requirements-serve.txt ./mlops/
RUN pip install --no-cache-dir -r mlops/requirements-serve.txt

COPY --from=builder --chown=mlops:mlops /app/mlops ./mlops
RUN mkdir -p /app/mlops/logs && chown -R mlops:mlops /app/mlops/logs

USER mlops

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "mlops.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
