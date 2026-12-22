"""Weather, past forecasts and air quality from Open-Meteo (free, no API key).

Four sources, all hourly, all returned with a UTC index and standard column names:

| function                   | what it is                                   | lead time | from     |
|----------------------------|----------------------------------------------|-----------|----------|
| fetch_archive              | reanalysis = best estimate of what happened  | -         | 1940     |
| fetch_historical_forecast  | first hours of each forecast run, stitched   | short     | 2017     |
| fetch_previous_runs        | the forecast issued N days before each hour  | 1, 2 days | 2024     |
| fetch_air_quality          | CAMS dust and aerosol optical depth          | -         | 2022-08  |

The performance model uses *observed* weather (archive + site sensors). The forecast
model must only use what was known at forecast time: previous runs are the honest
source; historical forecasts have very short lead times and give optimistic errors.

Timestamps: Open-Meteo labels hourly radiation and precipitation with the END of the
hour they cover ("preceding hour mean"). Our resampled production uses the same
convention, so a row at 13:00 describes 12:00-13:00 in both.

Every HTTP response is cached on disk (requests-cache), requests are retried with
backoff, and uncached calls are spaced out to stay far below the free-tier limits.
"""

import time
from datetime import date, timedelta
from functools import lru_cache
from typing import Any

import pandas as pd
import requests
import requests_cache
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from solarops.config import Site, data_path, load_settings

# Open-Meteo variable -> our column name.
WEATHER_VARIABLES = {
    "shortwave_radiation": "ghi_wm2",
    "direct_normal_irradiance": "dni_wm2",
    "diffuse_radiation": "dhi_wm2",
    "global_tilted_irradiance": "gti_wm2",
    "temperature_2m": "temp_air_c",
    "relative_humidity_2m": "rh_pct",
    "cloud_cover": "cloud_cover_pct",
    "wind_speed_10m": "wind_speed_ms",
    "precipitation": "precip_mm",
    "rain": "rain_mm",
    "snowfall": "snowfall_cm",
}
# Previous Runs: fewer variables, the ones a forecast model needs.
FORECAST_VARIABLES = {
    k: WEATHER_VARIABLES[k]
    for k in [
        "shortwave_radiation",
        "direct_normal_irradiance",
        "diffuse_radiation",
        "global_tilted_irradiance",
        "temperature_2m",
        "cloud_cover",
        "wind_speed_10m",
        "precipitation",
    ]
}
AIR_QUALITY_VARIABLES = {"dust": "dust_ugm3", "aerosol_optical_depth": "aod_550"}


@lru_cache
def _session() -> requests.Session:
    """Cached session (responses never expire: past data does not change)."""
    cfg = load_settings()["openmeteo"]
    cache_file = data_path("cache") / "openmeteo" / "http_cache"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    session = requests_cache.CachedSession(str(cache_file), backend="sqlite", expire_after=-1)
    retry = Retry(
        total=cfg["max_retries"],
        backoff_factor=2,  # 2, 4, 8, ... seconds
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        respect_retry_after_header=True,
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


class WeatherUnavailable(ConnectionError):
    """Open-Meteo could not be reached or refused the request (the API answers 503)."""


@lru_cache
def _live_session() -> requests.Session:
    """Session for LIVE forecasts: responses expire (a forecast is refreshed every few
    hours), stored apart from the never-expiring historical cache."""
    cfg = load_settings()["openmeteo"]
    cache_file = data_path("cache") / "openmeteo" / "live_cache"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    session = requests_cache.CachedSession(
        str(cache_file),
        backend="sqlite",
        expire_after=timedelta(minutes=cfg["live_cache_minutes"]),
    )
    retry = Retry(
        total=cfg["live_max_retries"],
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def _get_json(
    url: str,
    params: dict[str, Any],
    session: requests.Session | None = None,
    attempts: int | None = None,
    timeout: float = 120,
) -> dict[str, Any]:
    """GET with cache and retries; pause after each real (uncached) call.

    The adapter retries failed requests (429, 5xx). A response body that breaks while
    being read (ChunkedEncodingError) is not covered by it, so it is retried here.
    """
    session = session or _session()
    attempts = attempts or load_settings()["openmeteo"]["max_retries"]  # + timeouts
    for attempt in range(1, attempts + 1):
        try:
            response = session.get(url, params=params, timeout=timeout)
            break
        except (
            requests.exceptions.ChunkedEncodingError,
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
        ):
            if attempt == attempts:
                raise
            time.sleep(2**attempt)
    if not getattr(response, "from_cache", False):
        time.sleep(load_settings()["openmeteo"]["min_seconds_between_calls"])
    if response.status_code != 200:
        reason = response.json().get("reason", response.text[:200])
        raise RuntimeError(f"Open-Meteo error {response.status_code}: {reason}")
    return response.json()


def parse_hourly(payload: dict[str, Any], rename: dict[str, str]) -> pd.DataFrame:
    """The 'hourly' block of a response -> DataFrame with a UTC index."""
    hourly = payload["hourly"]
    index = pd.DatetimeIndex(pd.to_datetime(hourly["time"]), name="time").tz_localize("UTC")
    columns = {rename.get(k, k): v for k, v in hourly.items() if k != "time"}
    return pd.DataFrame(columns, index=index).astype("float64")


def date_chunks(start: date, end: date, days: int) -> list[tuple[date, date]]:
    """Split [start, end] into consecutive chunks of at most `days` days."""
    chunks = []
    while start <= end:
        stop = min(start + timedelta(days=days - 1), end)
        chunks.append((start, stop))
        start = stop + timedelta(days=1)
    return chunks


def openmeteo_azimuth(azimuth_deg: float) -> float:
    """Our azimuth (180 = south, compass) -> Open-Meteo's (0 = south, -90 = east)."""
    return azimuth_deg - 180


def _fetch(
    url: str,
    site: Site,
    start: date,
    end: date,
    variables: list[str],
    rename: dict[str, str],
    extra: dict[str, Any] | None = None,
) -> pd.DataFrame:
    params: dict[str, Any] = {
        "latitude": site.latitude,
        "longitude": site.longitude,
        "timezone": "GMT",
        "wind_speed_unit": "ms",
        "tilt": site.tilt_deg,
        "azimuth": openmeteo_azimuth(site.azimuth_deg),
        "hourly": ",".join(variables),
        **(extra or {}),
    }
    parts = []
    for chunk_start, chunk_end in date_chunks(
        start, end, load_settings()["openmeteo"]["chunk_days"]
    ):
        params.update(start_date=chunk_start.isoformat(), end_date=chunk_end.isoformat())
        parts.append(parse_hourly(_get_json(url, params), rename))
    df = pd.concat(parts)
    return df[~df.index.duplicated()].sort_index()


def fetch_archive(site: Site, start: date, end: date) -> pd.DataFrame:
    """Reanalysis weather (what actually happened, as well as can be reconstructed)."""
    cfg = load_settings()["openmeteo"]
    return _fetch(
        cfg["archive_url"],
        site,
        start,
        end,
        list(WEATHER_VARIABLES),
        WEATHER_VARIABLES,
        {"models": cfg["archive_model"]},
    )


def fetch_historical_forecast(site: Site, start: date, end: date) -> pd.DataFrame:
    """Stitched short-lead forecasts. Optimistic as forecast-model input (see module doc)."""
    cfg = load_settings()["openmeteo"]
    df = _fetch(
        cfg["historical_forecast_url"],
        site,
        start,
        end,
        list(FORECAST_VARIABLES),
        FORECAST_VARIABLES,
        {"models": cfg["forecast_model"]},
    )
    return df.add_prefix("hfc_")


def fetch_previous_runs(site: Site, start: date, end: date) -> pd.DataFrame:
    """Forecasts issued N days before each hour (N from settings, e.g. 1 and 2).

    Columns are named like 'ghi_wm2_d1': the GHI for this hour as forecast by the run
    available about 24 h earlier.
    """
    cfg = load_settings()["openmeteo"]
    variables, rename = [], {}
    for day in cfg["previous_runs_days"]:
        for om_name, our_name in FORECAST_VARIABLES.items():
            variables.append(f"{om_name}_previous_day{day}")
            rename[f"{om_name}_previous_day{day}"] = f"{our_name}_d{day}"
    return _fetch(
        cfg["previous_runs_url"],
        site,
        start,
        end,
        variables,
        rename,
        {"models": cfg["previous_runs_model"]},
    )


def fetch_air_quality(site: Site, start: date, end: date) -> pd.DataFrame:
    """CAMS dust (ug/m3, near the ground) and aerosol optical depth at 550 nm.

    Data only exists from settings 'air_quality_start' (2022-08); earlier dates are
    returned as missing values without calling the API.
    """
    cfg = load_settings()["openmeteo"]
    first = date.fromisoformat(cfg["air_quality_start"])
    full_index = pd.date_range(
        pd.Timestamp(start, tz="UTC"),
        pd.Timestamp(end, tz="UTC") + pd.Timedelta(hours=23),
        freq="h",
        name="time",
    )
    empty = pd.DataFrame(
        index=full_index, columns=list(AIR_QUALITY_VARIABLES.values()), dtype="float64"
    )
    if end < first:
        return empty
    url = cfg["air_quality_url"]
    params = {"latitude": site.latitude, "longitude": site.longitude, "timezone": "GMT"}
    parts = []
    for chunk_start, chunk_end in date_chunks(max(start, first), end, cfg["chunk_days"]):
        params.update(
            hourly=",".join(AIR_QUALITY_VARIABLES),
            start_date=chunk_start.isoformat(),
            end_date=chunk_end.isoformat(),
        )
        parts.append(parse_hourly(_get_json(url, params), AIR_QUALITY_VARIABLES))
    df = pd.concat(parts)
    return df[~df.index.duplicated()].reindex(full_index)


def fetch_live(site: Site, past_days: int, forecast_days: int) -> pd.DataFrame:
    """Latest forecast run for a site: `past_days` of recent hours (best estimate of what
    happened, incl. rain) and `forecast_days` ahead, hourly, UTC, our column names
    (FORECAST_VARIABLES). Raises WeatherUnavailable when Open-Meteo can't answer."""
    cfg = load_settings()["openmeteo"]
    params = {
        "latitude": site.latitude,
        "longitude": site.longitude,
        "timezone": "GMT",
        "wind_speed_unit": "ms",
        "tilt": site.tilt_deg,
        "azimuth": openmeteo_azimuth(site.azimuth_deg),
        "hourly": ",".join(FORECAST_VARIABLES),
        "models": cfg["live_model"],
        "past_days": past_days,
        "forecast_days": forecast_days,
    }
    try:
        payload = _get_json(
            cfg["forecast_url"], params, _live_session(), cfg["live_max_retries"], timeout=20
        )
    except (requests.RequestException, RuntimeError) as err:
        raise WeatherUnavailable(f"Open-Meteo forecast unavailable: {err}") from err
    return parse_hourly(payload, FORECAST_VARIABLES)
