# SolarOps

[![CI](https://github.com/GhassenChaouch/solarops/actions/workflows/ci.yml/badge.svg)](https://github.com/GhassenChaouch/solarops/actions/workflows/ci.yml)

End-to-end MLOps platform for solar operations & maintenance: performance monitoring,
fault and soiling detection, cost-aware panel-cleaning recommendations, and 48-hour
production forecasts for any location (Tunisian cities are first-class sites).

> The app (data, models, monitoring, API, dashboard) is built. MLOps layer: MLflow
> tracking and model registry, DVC data and pipeline versioning, Prefect flows with a
> replay simulator, Docker, and CI/CD (GitHub Actions) are done; the cloud comes next.

## Features

- **Monitoring**: expected vs actual production, with alerts for dead inverters, partial
  losses, soiling, shading, snow and over-performance (sensor problems).
- **Cleaning advice**: clean only when it pays, at the economic threshold, unless rain is
  forecast. STEG tariff and installer prices from public sources.
- **Forecasting**: power 1-48 h ahead for any location, from the live ECMWF forecast,
  scored against persistence, physics and clear-sky baselines.
- **Sales quotes**: yearly yield (P90), STEG bill before/after, PROSOL subsidy, payback.

## Data sources

- [NREL PVDAQ](https://data.openei.org/) (public S3 bucket `oedi-data-lake`, prefix `pvdaq/`)
- [Open-Meteo](https://open-meteo.com/) (weather, forecasts, air quality)
- [pvlib](https://pvlib-python.readthedocs.io/) (solar geometry and PV simulation)

## Architecture

```
PVDAQ + Open-Meteo --> ingestion (Phase 2) --> data/processed/*.parquet
                                                  |
                        features/build.py  (one feature pipeline: training AND serving)
                                                  |
             models/ (Phase 3: performance + forecast LightGBM, metrics.json)
                                                  |
      monitoring/ (Phase 4: alerts, soiling, cleaning) --> data/processed/monitoring/
                                                  |
                  api/ (FastAPI: reads models + outputs, live Open-Meteo)
                                                  |
                  dashboard/ (Streamlit: only talks to the API)
```

## Quickstart (Windows, PowerShell)

```powershell
uv sync
uv run python -m pytest
```

Get the data and models (DVC, from the remote in `.dvc/config`: for now a local folder,
`C:/Users/ASUS/dvc-storage`; a cloud bucket comes with deployment), then rebuild only
what is out of date:

```powershell
uv run python -m dvc pull
uv run python -m dvc repro     # build@<site> x 10 -> train -> monitor (dvc.yaml)
```

Or build everything from the sources by hand (first run downloads data and weather:
long; then cached):

```powershell
uv run python scripts/build_processed.py     # Phase 2: hourly data + weather
uv run python scripts/train_models.py        # Phase 3: models/ + metrics.json, logged to MLflow
uv run python scripts/run_monitoring.py      # Phase 4: alerts, soiling, cleaning
```

Every training run is logged to MLflow (local store `mlflow.db`, or the server in
`MLFLOW_TRACKING_URI`), and the served models are registered with a `champion` alias
that moves only to a better model. Browse runs and the registry at http://localhost:5000:

```powershell
uv run python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

`--no-track` trains without MLflow. Details: `docs/learning/phase-6-mlflow.md`.

Daily monitoring runs as Prefect flows on a **replay** of each site's last year (the
data is historical, so a virtual clock feeds it back one day at a time). Two terminals:

```powershell
uv run python -m prefect server start                # UI: http://127.0.0.1:4200
```

```powershell
$env:PREFECT_API_URL = "http://127.0.0.1:4200/api"
uv run python scripts/run_replay.py start --inject   # new replay, one synthetic fault per site
uv run python scripts/run_replay.py days 30          # fast-forward 30 days
uv run python scripts/serve_flows.py                 # or: run on the schedules (daily, monthly)
```

New alerts appear on the dashboard's **Live monitoring** page (with whether each injected
test fault was caught), in the Prefect UI (Artifacts) and in `data/live/alerts.csv`.
Details: `docs/learning/phase-8-prefect.md`.

Run the API and the dashboard (two terminals):

```powershell
uv run python -m uvicorn solarops.api.main:app --port 8000
uv run python -m streamlit run src/solarops/dashboard/app.py
```

API docs at http://localhost:8000/docs, dashboard at http://localhost:8501. The dashboard
finds the API with `SOLAROPS_API_URL` (default `http://localhost:8000`). It is written
for a client presentation: plain words, one question per page, losses in TND. The
sidebar **Technical view** switch shows the model details again. Run it from the repo
root so it picks up the theme in `.streamlit/config.toml`.

| Endpoint | What it returns |
|---|---|
| `GET /health` | status, loaded models, monitoring files |
| `GET /sites` | registered sites |
| `GET /expected?site_id&start&end` | expected vs actual, hourly and daily (measured sites) |
| `GET /alerts?site_id&kind&since` | alerts of the last monitoring run |
| `GET /cleaning?site_id` or `?lat&lon` | today's cleaning advice from live weather |
| `GET /forecast?site_id` or `?lat&lon&kwp` | next 48 h of power, anywhere |
| `POST /estimate` | yield, bill saving and payback for a quote |
| `GET /live` | replay clock, live alert log, test-fault outcomes |
| `GET /live/daily?site_id&days` | produced vs expected per replay day |

## Run with Docker

Needs only Docker Desktop. `data/` and `models/` are mounted from this folder
(`dvc pull` first on a new machine).

```powershell
docker compose up --build
```

API at http://localhost:8000/docs and dashboard at http://localhost:8501, healthy in
about 20 s. Add the engineering tools when needed:

```powershell
docker compose --profile pipelines up -d
```

```powershell
docker compose --profile mlflow up -d mlflow
```

Prefect UI at http://localhost:4200 (the daily monitoring runs at 06:00 Tunis time) and
MLflow at http://localhost:5000. The monthly training stays on the host: it needs git
and the DVC remote. Ports can be changed in `.env` (see `.env.example`). Details:
`docs/learning/phase-9-docker.md`.

## CI/CD

`.github/workflows/ci.yml` runs on every push and pull request to `main`:

| Job | Checks |
|---|---|
| `lint` | pre-commit: ruff, whitespace, YAML/TOML, large files |
| `test` | the whole pytest suite, offline, on the locked dependencies |
| `docker` | builds the image, starts API + dashboard with compose, checks their health |

On `main`, the tested image is published to `ghcr.io/ghassenchaouch/solarops` (tags
`latest` and the short commit SHA):

```powershell
docker pull ghcr.io/ghassenchaouch/solarops:latest
```

Dependabot opens weekly update pull requests (Python libraries, actions, base image),
and CI checks each one. Details: `docs/learning/phase-10-cicd.md`.

## Project layout

See [CLAUDE.md](CLAUDE.md#repository-layout). What each phase built and why:
`docs/learning/phase-*.md`.

## Results

- **Performance model** (expected power): RMSE 2.6-5.7 % of capacity with site sensors,
  vs 7.8-13.6 % for physics alone (yearly cross-validation; 1403, mostly missing data, ~21 %).
- **Forecast** (2107, 2025 test, all horizons): RMSE 10.0 % vs 10.9 % physics,
  15.3 % persistence; the no-lag version served by the API: 10.3 %.
- **Fault detection** on injected faults: recall 0.85, median delay 1 day, right cause
  73 %, 3.6 false alarms per site-year (with site sensors).
- **Cleaning**: at 150 TND a visit, cleaning a 10 kWp home barely pays; at 20-60 TND it
  saves 50-650 TND a year, most in the dry south.

## License

_TODO_
