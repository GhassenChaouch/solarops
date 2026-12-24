"""SolarOps API (FastAPI).

Run (from the repo root):
    uv run python -m uvicorn solarops.api.main:app --reload
Docs at http://localhost:8000/docs

The routes only check inputs and shape outputs; the work is in api/service.py, plain
functions that other code (pipelines, notebooks) can call too.
"""

from collections.abc import Callable
from dataclasses import replace
from datetime import date
from functools import lru_cache
from importlib.metadata import version
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query

from solarops.api import schemas, service
from solarops.api.store import Store
from solarops.config import Site, load_sites
from solarops.ingestion.openmeteo import WeatherUnavailable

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


def run[T](work: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Call a service function and map its exceptions to HTTP errors."""
    try:
        return work(*args, **kwargs)
    except LookupError as err:
        raise HTTPException(404, str(err)) from err
    except WeatherUnavailable as err:
        raise HTTPException(503, str(err)) from err
    except ValueError as err:
        raise HTTPException(422, str(err)) from err


def resolve_site(
    site_id: str | None,
    lat: float | None,
    lon: float | None,
    kwp: float,
    tilt: float,
    azimuth: float | None,
) -> Site:
    if site_id:
        return site_or_404(site_id)
    if lat is None or lon is None:
        raise HTTPException(422, "give site_id, or lat and lon")
    if azimuth is None:
        azimuth = 180.0 if lat >= 0 else 0.0
    return service.custom_site(lat, lon, kwp, tilt, azimuth)


def located_site(
    site_id: Annotated[str | None, Query(description="a registered site, or give lat/lon")] = None,
    lat: Annotated[float | None, Query(ge=-90, le=90)] = None,
    lon: Annotated[float | None, Query(ge=-180, le=180)] = None,
    kwp: Annotated[float, Query(gt=0, le=100_000, description="capacity, kWp")] = 10.0,
    tilt: Annotated[float, Query(ge=0, le=90)] = 30.0,
    azimuth: Annotated[
        float | None, Query(ge=0, lt=360, description="180 = south; default: toward the equator")
    ] = None,
) -> Site:
    """Dependency: a registered site, or a system at any latitude/longitude."""
    return resolve_site(site_id, lat, lon, kwp, tilt, azimuth)


SiteDep = Annotated[Site, Depends(located_site)]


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


@app.get("/expected", response_model=schemas.Expected, tags=["monitoring"])
def expected(
    store: StoreDep,
    site_id: str,
    start: date,
    end: date,
    feature_set: Annotated[
        schemas.FeatureSetName | None,
        Query(description="default: with site sensors when that model exists"),
    ] = None,
) -> dict[str, Any]:
    """Expected vs actual power of a measured site (UTC dates, end included, max 31 days)."""
    return run(service.expected_power, store, site_or_404(site_id), start, end, feature_set)


@app.get("/alerts", response_model=list[schemas.Alert], tags=["monitoring"])
def alerts(
    store: StoreDep,
    site_id: str | None = None,
    kind: schemas.AlertKind | None = None,
    since: Annotated[date | None, Query(description="detected on or after this date")] = None,
) -> list[dict[str, Any]]:
    """Alerts from the latest monitoring run, newest first."""
    if site_id:
        site_or_404(site_id)
    return run(service.alerts, store, site_id, kind, since)


@app.get("/forecast", response_model=schemas.Forecast, tags=["forecast"])
def forecast(store: StoreDep, site: SiteDep) -> dict[str, Any]:
    """Power for the next 48 h, anywhere, from the latest Open-Meteo forecast."""
    return run(service.forecast, store, site)


@app.get("/cleaning", response_model=schemas.CleaningAdvice, tags=["cleaning"])
def cleaning_advice(
    store: StoreDep,
    site: SiteDep,
    last_cleaned: Annotated[date | None, Query(description="date of the last cleaning")] = None,
) -> dict[str, Any]:
    """Clean now, wait for the forecast rain, or not yet, with the numbers behind it."""
    return run(service.cleaning_advice, store, site, last_cleaned)


@app.post("/estimate", response_model=schemas.Estimate, tags=["sales"])
def estimate(request: schemas.EstimateRequest) -> dict[str, Any]:
    """Quote for a new system: yearly yield, STEG bill before/after, payback.

    For a registered site its own size and orientation are replaced by the request's.
    """
    site = resolve_site(
        request.site_id,
        request.latitude,
        request.longitude,
        request.capacity_kwp,
        request.tilt_deg,
        request.azimuth_deg,
    )
    if request.site_id:  # quote a new system at that place, with the requested size
        site = replace(
            site,
            capacity_kwp=request.capacity_kwp,
            tilt_deg=request.tilt_deg,
            azimuth_deg=request.azimuth_deg if request.azimuth_deg is not None else 180.0,
        )
    return run(
        service.estimate,
        site,
        request.monthly_consumption_kwh,
        request.price_tnd,
        request.subsidy_tnd,
    )


@app.get("/live", response_model=schemas.LiveStatus, tags=["live"])
def live(store: StoreDep) -> dict[str, Any]:
    """Live monitoring (replay simulator): virtual date, alerts as they were reported,
    and whether the injected test faults were caught. 404 if no replay was started."""
    return run(service.live_status, store)


@app.get("/live/daily", response_model=list[schemas.LiveDay], tags=["live"])
def live_daily(
    store: StoreDep,
    site_id: str,
    days: Annotated[int, Query(ge=1, le=366)] = 60,
) -> list[dict[str, Any]]:
    """Produced vs expected energy per day, for the last `days` replay days of a site."""
    return run(service.live_daily, store, site_or_404(site_id), days)
