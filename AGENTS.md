# SolarOps — ML platform for solar operations & maintenance

## What this project is
An end-to-end MLOps portfolio project. It helps a solar installation company (example: an installer in Tunisia) to:
1. **Monitor** installed systems: compare actual production with *expected* production and raise alerts (fault, soiling/dust, shading).
2. **Schedule panel cleaning**: estimate soiling losses, use the rain forecast, and recommend cleaning only when it pays off.
3. **Forecast** production 48h ahead for any location in the world (Tunisian cities are first-class sites).
4. (Nice to have) Estimate yield and savings for sales quotes, rank sites for maintenance, and generate monthly customer reports.

The owner of this repo is building it to learn and to show on a CV. **The AI agent writes all the code**, including the core ML logic (features, models, fault detection, soiling, cleaning logic), the boilerplate and, when asked, the infra; it explains every choice so the owner can defend it in an interview (learning note per phase). When unsure, ask before adding scope.

## Data sources
- **NREL PVDAQ** (public AWS S3 bucket `oedi-data-lake`, prefix `pvdaq/`, parquet). Real production data from US PV systems, mostly at 15-min intervals, plus system metadata (lat/lon, tilt, azimuth, capacity). Historical only, so it is replayed with a "virtual clock" to simulate live data.
- **Open-Meteo** (no API key, free for non-commercial use, rate-limited): historical weather (archive API), historical forecasts (historical-forecast API), live forecasts, satellite radiation, and air quality (dust, aerosol optical depth). **Always cache responses** to disk.
- **pvlib**: solar position, clear-sky irradiance, POA transposition, cell temperature, and simulated production for sites with no real data (e.g. Tunis, Sfax, Tozeur, Gabès, Bizerte).

## Two different models (important: avoid leakage)
1. **Performance model**: *observed* weather → expected power. Used for monitoring, fault and soiling detection.
2. **Forecast model**: *forecast* weather (as it was known at forecast time) → future power, 1–48h horizon.
Never train the forecast model on observed weather. Always split by time, never randomly. Report skill scores against baselines (persistence, raw NWP-based physics, clear-sky).

## Conventions
- **All timestamps in UTC**, timezone-aware. Convert to local time only for display.
- Python 3.12, dependency management with **uv** (`uv add`, `uv run`). Don't add dependencies without saying why.
- `src/` layout, package name `solarops`. Type hints everywhere and small, testable functions.
- One feature pipeline module, used by **both** training and serving.
- Validate data with **Pandera** schemas before every pipeline step.
- Config in `configs/*.yaml`, secrets in `.env` (never committed; keep `.env.example` up to date).
- Lint and format with **ruff**. Tests with **pytest** in `tests/`. Pre-commit hooks must pass.
- `data/` is gitignored and versioned with **DVC**.
- Commit small, working steps with clear messages.

## Stack
pandas/pyarrow · pvlib · LightGBM · Pandera · DVC · MLflow (tracking + model registry) · Prefect (flows) · FastAPI + Pydantic · Streamlit · Evidently (drift) · Docker / Docker Compose · GitHub Actions (CI/CD, scheduled jobs) · deployment on GCP Cloud Run or Render.

## Repository layout
```
configs/            sites.yaml, settings
data/               raw/ interim/ processed/ cache/   (DVC, gitignored)
notebooks/          exploration only; reusable code goes in src/
src/solarops/
  config.py
  ingestion/        pvdaq.py, openmeteo.py, simulate.py
  validation/       schemas.py
  features/         build.py
  models/           baseline.py, performance.py, forecast.py
  monitoring/       faults.py, soiling.py, cleaning.py, drift.py
  pipelines/        Prefect flows: ingest, train, predict_monitor, replay
  api/              main.py, schemas.py
  dashboard/        app.py
tests/
docker/             api.Dockerfile, dashboard.Dockerfile
.github/workflows/  ci.yml, deploy.yml, daily.yml
```

## Common commands
- `uv sync` installs dependencies
- `uv run pytest` runs the tests
- `uv run ruff check . && uv run ruff format .` lints and formats
- `uv run pre-commit run --all-files`
- `docker compose up --build` runs the full local stack

## Plan (speedrun)
Day 0 setup · 1 PVDAQ exploration · 2 weather ingestion · 3 data quality + DVC · 4 features · 5 performance model · 6 forecast model · 7 fault injection + detection · 8 soiling + cleaning · 9 Prefect pipelines + replay · 10 FastAPI + Docker · 11 Streamlit · 12 CI · 13 cloud deploy · 14 CD · 15 scheduled jobs · 16 monitoring · 17 auto-retraining · 18 hardening · 19 README · 20 demo.
