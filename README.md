# SolarOps

End-to-end MLOps platform for solar operations & maintenance: performance monitoring,
fault and soiling detection, cost-aware panel-cleaning recommendations, and 48-hour
production forecasts for any location (Tunisian cities are first-class sites).

> 🚧 Work in progress.

## Features (planned)

- **Monitoring**: actual vs. expected production, with alerts for faults, soiling and shading.
- **Cleaning scheduler**: recommend cleaning only when it pays off, using the rain forecast.
- **Forecasting**: 1–48h ahead production forecasts, evaluated against baselines.

## Data sources

- [NREL PVDAQ](https://data.openei.org/) (public S3 bucket `oedi-data-lake`, prefix `pvdaq/`)
- [Open-Meteo](https://open-meteo.com/) (weather, forecasts, air quality)
- [pvlib](https://pvlib-python.readthedocs.io/) (solar geometry and PV simulation)

## Architecture

_TODO_

## Quickstart

```powershell
uv sync
uv run pre-commit install
uv run pytest
```

## Project layout

See [CLAUDE.md](CLAUDE.md#repository-layout).

## Results

_TODO: model metrics and skill scores vs. baselines._

## License

_TODO_
