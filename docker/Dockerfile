# syntax=docker/dockerfile:1
# One image for every SolarOps service: the API, the dashboard, the Prefect server and
# its worker, and the MLflow UI. They share the code and the libraries; each compose
# service only runs a different command (docker-compose.yml).
#
# Code and libraries only: data/ and models/ are mounted at run time (DVC manages them).
#
#   docker build -f docker/Dockerfile -t solarops .

# --- build: install the locked dependencies with uv ----------------------------------
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.7 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# dependencies first: this layer is reused until uv.lock changes
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# then the project itself (editable: the code stays in /app/src, so configs/ and
# data/ are found next to it, as on a laptop)
COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# --- runtime: the virtualenv and the code, no build tools -----------------------------
FROM python:3.12-slim
# LightGBM needs the OpenMP runtime; curl is for the health checks
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 1000 solarops

WORKDIR /app
COPY --from=build /app/.venv ./.venv
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
COPY .streamlit ./.streamlit
COPY pyproject.toml dvc.yaml ./
# folders the services write to: mounted data, the MLflow store, Prefect's home
RUN mkdir -p data models mlstore /home/solarops/.prefect \
    && chown -R solarops:solarops data models mlstore /home/solarops/.prefect

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1
USER solarops

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["uvicorn", "solarops.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
