"""SolarOps API (FastAPI).

Run (from the repo root):
    uv run python -m uvicorn solarops.api.main:app --reload
Docs at http://localhost:8000/docs

The routes only check inputs and shape outputs; the work is in api/service.py, plain
functions that other code (pipelines, notebooks) can call too.
"""

from functools import lru_cache
from importlib.metadata import version
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException

from solarops.api import schemas
from solarops.api.store import Store
from solarops.config import Site, load_sites

MONITORING_OUTPUTS = ["alerts.csv", "cleaning_plan.csv", "cleaning_backtest.csv"]


@lru_cache
def default_store() -> Store:
    return Store.default()


def get_store() -> Store:
    """Dependency: the shared Store (tests override it)."""
    return default_store()


StoreDep = Annotated[Store, Depends(get_store)]


def site_or_404(site_id: str) -> Site:
    sites = load_sites()
    if site_id not in sites:
        raise HTTPException(404, f"unknown site '{site_id}'; see /sites")
    return sites[site_id]


app = FastAPI(
    title="SolarOps API",
    version=version("solarops"),
    description="Expected power, alerts, cleaning advice, 48 h forecasts and quotes "
    "for solar systems.",
)


@app.get("/health", response_model=schemas.Health, tags=["service"])
def health(store: StoreDep) -> schemas.Health:
    """Is the service up, and which models and data files does it see?"""
    models = store.model_names()
    outputs = {name: store.monitoring_file(name).exists() for name in MONITORING_OUTPUTS}
    return schemas.Health(
        status="ok" if models and all(outputs.values()) else "degraded",
        version=version("solarops"),
        models=models,
        processed_sites=store.processed_sites(),
        monitoring_outputs=outputs,
    )


@app.get("/sites", response_model=list[schemas.SiteOut], tags=["sites"])
def sites(store: StoreDep) -> list[schemas.SiteOut]:
    """All registered sites (configs/sites.yaml), with what the API can do for each."""
    return [
        schemas.SiteOut(
            id=s.id,
            name=s.name,
            kind=s.kind,
            latitude=s.latitude,
            longitude=s.longitude,
            timezone=s.timezone,
            capacity_kwp=s.capacity_kwp,
            tilt_deg=s.tilt_deg,
            azimuth_deg=s.azimuth_deg,
            has_measured_data=s.kind != "simulated",
            has_performance_model=store.has_model(f"{s.id}_performance_weather"),
            data_start=s.data_start,
            data_end=s.data_end,
        )
        for s in load_sites().values()
    ]
