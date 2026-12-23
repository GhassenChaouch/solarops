# SolarOps — ML platform for solar operations & maintenance

## What this project is
An end-to-end MLOps portfolio project. It helps a solar installation company (example: an installer in Tunisia) to:
1. **Monitor** installed systems: compare actual production with *expected* production and raise alerts (fault, soiling/dust, shading).
2. **Schedule panel cleaning**: estimate soiling losses, use the rain forecast, and recommend cleaning only when it pays off.
3. **Forecast** production 48h ahead for any location in the world (Tunisian cities are first-class sites).
4. (Nice to have) Estimate yield and savings for sales quotes, rank sites for maintenance, and generate monthly customer reports.

## Who builds what
- **Claude Code builds the app**: data, features, models, fault/soiling/cleaning logic, API code and dashboard, following `PLAYBOOK.md` phase by phase.
- **The owner builds the MLOps layer**: MLflow, DVC, Prefect pipelines, Docker, CI/CD, cloud deployment, monitoring, retraining. Don't build those unless asked. Leave clean hooks for them instead: plain functions, models saved to files plus a metrics JSON, config in YAML.
- The owner must be able to explain every part in an interview. So for each phase:
  - Plan first and wait for the owner's OK before writing code.
  - Make small commits with clear messages.
  - Finish with a learning note in `docs/learning/` (format described in `PLAYBOOK.md`).
  - Stop at the end of the phase. Don't start the next phase on your own.

## Environment (important)
- **Windows + PowerShell.** Give PowerShell commands.
- Windows Smart App Control blocks new .exe files. So:
  - Run tests with `uv run python -m pytest`, not `uv run pytest`.
  - Don't run pre-commit locally. It runs in CI later.
  - Prefer `uv run python -m <tool>` when a tool's .exe is blocked.
- Before each commit: `uv run ruff check --fix .; uv run ruff format .; uv run python -m pytest`

## Data sources
- **NREL PVDAQ**, public S3 bucket `oedi-data-lake` (region us-west-2). Access with boto3 and `signature_version=UNSIGNED`, no account needed.
  - Metadata: `pvdaq/parquet/{system,site,mount,metrics,inverters,modules,meters,other-instruments}/`. It's already downloaded to `data/raw/pvdaq/metadata/` by `scripts/download_pvdaq_metadata.py`.
  - Production data: `pvdaq/parquet/pvdata/system_id=<id>/year=<YYYY>/month=<M>/day=<D>/`. It's in **long format** with columns `system_id, measured_on (local), utc_measured_on, metric_id, value`. Join `metric_id` to `metrics` to get the sensor name and units, then pivot to one column per sensor.
  - Solar Data Prize sites (commercial, one folder per site, each with `data/` and `metadata/`): `pvdaq/2023-solar-data-prize/{2105,2107,7333,7333_5_min,9068,9069}_OEDI/`.
  - Known metadata quirks: 157 systems; numbers stored as text; many empty fields; placeholder dates like `1960-01-01`; `system.power` has no unit (probably kW, so confirm on real data); a system can have several mounts.
  - `scripts/find_pvdaq_candidates.py` ranks systems and writes `data/interim/pvdaq_candidates.csv`.
- **Open-Meteo** (no API key, free for non-commercial use, rate-limited): historical weather (archive API), historical forecasts (historical-forecast API), live forecasts, satellite radiation, and air quality (dust, aerosol optical depth). **Always cache responses** to disk.
- **pvlib**: solar position, clear-sky irradiance, POA transposition, cell temperature, and simulated production for sites with no real data (Tunis, Sfax, Tozeur, Gabès, Bizerte, listed in `configs/sites.yaml`).

## Two different models (important: avoid leakage)
1. **Performance model**: *observed* weather → expected power. Used for monitoring, fault and soiling detection.
2. **Forecast model**: *forecast* weather (as it was known at forecast time) → future power, 1–48h horizon.
Never train the forecast model on observed weather. Always split by time, never randomly. Report skill scores against baselines (persistence, physics-only pvlib, clear-sky).

## Conventions
- **All timestamps in UTC**, timezone-aware. Convert to local time only for display.
- Python 3.12, dependency management with **uv** (`uv add`). Say why when you add a dependency.
- `src/` layout, package name `solarops`. Type hints everywhere and small, testable functions.
- One feature pipeline module, used by **both** training and serving.
- Validate data with **Pandera** schemas.
- Config in `configs/*.yaml`, secrets in `.env` (never committed; keep `.env.example` up to date).
- Lint and format with ruff. Tests with pytest in `tests/`. Tests must not hit the network: use small fixtures.
- `data/` is gitignored. Notebooks are for exploration only, and reusable code goes in `src/`.
- Exploration scripts go in `scripts/`.

## Repository layout
```
configs/            sites.yaml, settings
data/               raw/ interim/ processed/ cache/   (gitignored)
docs/learning/      one learning note per phase
notebooks/          exploration and results
scripts/            one-off exploration scripts
src/solarops/
  config.py
  ingestion/        pvdaq.py, openmeteo.py, simulate.py
  validation/       schemas.py
  features/         build.py
  models/           baseline.py, performance.py, forecast.py
  monitoring/       faults.py, soiling.py, cleaning.py
  api/              main.py, schemas.py
  dashboard/        app.py
tests/
docker/             (owner)
.github/workflows/  (owner)
```
