"""Build the processed dataset of one site: production + weather on one hourly UTC index.

    production (PVDAQ / Data Prize / pvlib simulation)
        -> interim 15-min       data/interim/<site>_15min.parquet
        -> cleaned 15-min       data/interim/<site>_15min_clean.parquet  (kept for Phase 4)
        -> hourly               (means; flags combined)
        + weather               archive, historical forecast, previous runs, air quality
        -> processed hourly     data/processed/<site>.parquet
        + quality report        data/processed/<site>_quality.json

`build_site` is a plain function with no orchestration, so a Prefect flow (or any
scheduler) can call it.
"""

import json
from datetime import date
from typing import Any

import pandas as pd

from solarops.config import Site, data_path, get_site, load_settings
from solarops.ingestion import dataprize, openmeteo, pvdaq, simulate
from solarops.ingestion.clean import clean
from solarops.validation import schemas
from solarops.validation.schemas import FLAG_COLUMNS

MEASURED_COLUMNS = ["ac_power_w", "poa_wm2", "module_temp_c", "ambient_temp_c"]


def load_interim(site: Site, refresh: bool = False) -> pd.DataFrame:
    """15-min production table, from data/interim/ if already built."""
    path = data_path("interim") / f"{site.id}_15min.parquet"
    if path.exists() and not refresh:
        df = pd.read_parquet(path)
    else:
        df = pvdaq.load_site(site) if site.kind == "pvdaq" else dataprize.load_site(site)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
    # Complete 15-min grid: months without any data become NaN rows instead of holes.
    df = df.asfreq("15min")
    df.index.name = "time"
    return schemas.interim_15min.validate(df)


def to_hourly(cleaned: pd.DataFrame, min_coverage: float) -> pd.DataFrame:
    """15-min cleaned table -> hourly (bins labelled by their end, like the weather).

    Values: mean, kept if enough quarter-hours are present. Flags: an hour is night only
    if all of it is night; any other flag in any quarter flags the hour. An hour is
    valid if it is not all night, has AC and POA, and no quarter has a problem flag
    (night quarters at sunrise/sunset are fine: their zero power is real).
    """
    bins = {"rule": "1h", "label": "right", "closed": "right"}
    values = cleaned[MEASURED_COLUMNS].resample(**bins).mean()
    coverage = cleaned[MEASURED_COLUMNS].resample(**bins).count() / 4
    hourly = values.where(coverage >= min_coverage)
    flags = cleaned[FLAG_COLUMNS].astype(bool).resample(**bins).max()
    flags["flag_night"] = cleaned["flag_night"].astype(bool).resample(**bins).min()
    hourly = pd.concat([hourly, flags], axis=1)
    problems = flags[["flag_outlier", "flag_stuck", "flag_ratio", "flag_outage"]].any(axis=1)
    hourly["is_valid"] = (
        ~flags["flag_night"] & hourly["ac_power_w"].notna() & hourly["poa_wm2"].notna() & ~problems
    )
    return hourly


def simulated_hourly(site: Site, start: date, end: date) -> pd.DataFrame:
    """Production table for a site without a meter, in the same layout as measured sites."""
    sim = simulate.simulate_site(site, start, end)
    out = pd.DataFrame(
        {
            "ac_power_w": sim["ac_power_w"],
            "poa_wm2": sim["poa_wm2"],
            "module_temp_c": sim["cell_temp_c"],
            "ambient_temp_c": float("nan"),  # the weather columns hold air temperature
        },
        index=sim.index,
    )
    for flag in FLAG_COLUMNS:
        out[flag] = False
    out["flag_night"] = sim["solar_elevation_deg"] < 0
    out["is_valid"] = ~out["flag_night"]
    out.index.name = "time"
    return out


def weather_for(site: Site, start: date, end: date) -> pd.DataFrame:
    """All weather sources for [start, end], with the same columns for every site.

    Sources outside their available period are not requested; their columns are NaN.
    """
    cfg = load_settings()
    archive = openmeteo.fetch_archive(site, start, end)
    parts = [archive]

    hfc_start = max(start, date(2017, 1, 1))
    if hfc_start <= end:
        parts.append(openmeteo.fetch_historical_forecast(site, hfc_start, end))

    prev_start = max(start, date(2024, 3, 1))
    if prev_start <= end:
        parts.append(openmeteo.fetch_previous_runs(site, prev_start, end))

    parts.append(openmeteo.fetch_air_quality(site, start, end))
    weather = pd.concat(parts, axis=1).reindex(archive.index)

    expected = (
        [f"hfc_{c}" for c in openmeteo.FORECAST_VARIABLES.values()]
        + [
            f"{c}_d{d}"
            for d in cfg["openmeteo"]["previous_runs_days"]
            for c in openmeteo.FORECAST_VARIABLES.values()
        ]
        + list(openmeteo.AIR_QUALITY_VARIABLES.values())
    )
    for column in expected:
        if column not in weather.columns:
            weather[column] = float("nan")
    weather.index.name = "time"
    return schemas.weather.validate(weather)


def build_site(site_id: str, refresh_interim: bool = False) -> dict[str, Any]:
    """Build data/processed/<site>.parquet and its quality report. Returns the report."""
    site = get_site(site_id)
    settings = load_settings()

    if site.kind == "simulated":
        start = date.fromisoformat(settings["simulation"]["start"])
        end = date.fromisoformat(settings["simulation"]["end"])
        hourly = simulated_hourly(site, start, end)
        report: dict[str, Any] = {"site": site.id, "source": "pvlib simulation"}
    else:
        interim = load_interim(site, refresh=refresh_interim)
        cleaned, report = clean(interim, site)
        cleaned = schemas.cleaned.validate(cleaned)
        cleaned.to_parquet(data_path("interim") / f"{site.id}_15min_clean.parquet")
        hourly = to_hourly(cleaned, settings["resample"]["min_coverage"])
        # keep the span that has production data
        has_data = hourly["ac_power_w"].notna()
        hourly = hourly.loc[has_data.idxmax() : has_data[::-1].idxmax()]
        start, end = hourly.index[0].date(), hourly.index[-1].date()
        report["source"] = site.kind

    weather = weather_for(site, start, end)
    processed = hourly.join(weather, how="inner")
    processed = schemas.processed.validate(processed)

    out_dir = data_path("processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    processed.to_parquet(out_dir / f"{site.id}.parquet")

    day = ~processed["flag_night"]
    report.update(
        {
            "period": [str(processed.index[0]), str(processed.index[-1])],
            "hourly_rows": len(processed),
            "hourly_valid_share_of_daytime": round(float(processed.loc[day, "is_valid"].mean()), 4),
            "weather_coverage": {
                "archive": round(float(processed["ghi_wm2"].notna().mean()), 4),
                "historical_forecast": round(float(processed["hfc_ghi_wm2"].notna().mean()), 4),
                "previous_runs": round(float(processed["ghi_wm2_d1"].notna().mean()), 4),
                "air_quality": round(float(processed["aod_550"].notna().mean()), 4),
            },
        }
    )
    (out_dir / f"{site.id}_quality.json").write_text(json.dumps(report, indent=2))
    return report
