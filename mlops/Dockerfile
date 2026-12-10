# syntax=docker/dockerfile:1
# Multi-stage build. Context = project root:  docker build -f mlops/Dockerfile -t crop-api .
#   build : installs the pinned training stack, verifies the data hash, runs analysis + training + quality gate
#           + pytest. If the gate fails, mlops.train exits 1 and the image build stops here.
#   serve : slim runtime with only the API, the exported champion model and its card; runs as a non-root user.

FROM python:3.11.7-slim@sha256:53d6284a40eae6b625f22870f5faba6c54f2a28db9027408f4dee111f1e885a2 AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10 PYTHONDONTWRITEBYTECODE=1 MLFLOW_DISABLE_AGENT_HINT=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY mlops/requirements-serve.txt mlops/requirements-train.txt mlops/requirements-lock.txt mlops/
RUN pip install -r mlops/requirements-train.txt -c mlops/requirements-lock.txt
COPY src/ src/
COPY data/ data/
COPY mlops/ mlops/
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=${GIT_COMMIT}
RUN python -m mlops.data --verify \
 && python -m mlops.analysis \
 && python -m mlops.train \
 && python -m pytest -q -p no:cacheprovider mlops/tests \
 && python -c "import joblib,sys; m=type(joblib.load('mlops/model/model.joblib')['pipeline'][-1]).__module__; \
sys.exit('champion needs xgboost: add it to requirements-serve.txt' if m.startswith('xgboost') else 0)"

FROM python:3.11.7-slim@sha256:53d6284a40eae6b625f22870f5faba6c54f2a28db9027408f4dee111f1e885a2 AS serve
ENV PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MODEL_DIR=/app/mlops/model REQUEST_LOG_PATH=/app/logs/requests.jsonl
WORKDIR /app
COPY mlops/requirements-serve.txt mlops/requirements-lock.txt /tmp/
RUN pip install -r /tmp/requirements-serve.txt -c /tmp/requirements-lock.txt \
 && useradd --create-home --uid 10001 app \
 && mkdir -p /app/logs && chown app /app/logs
COPY --from=build /app/mlops/__init__.py /app/mlops/api.py /app/mlops/
COPY --from=build /app/mlops/model /app/mlops/model
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=3).status == 200 else 1)"
# --no-access-log: uvicorn's access log prints the client IP; the API writes its own JSON log without personal data
CMD ["uvicorn", "mlops.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
