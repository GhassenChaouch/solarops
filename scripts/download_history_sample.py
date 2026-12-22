"""Day 1 - step 6: sample the whole history of the chosen systems (one day per week).

Downloading every day of 1-minute data would be several GB, so this script takes one day
per week over each system's full period. That is enough to see seasonality, long gaps,
sensor failures and slow trends such as soiling.

For each sampled day it computes:
  - AC energy (kWh) and POA insolation (kWh/m^2)
  - performance ratio PR = energy / (insolation x capacity_kWdc); about 0.75-0.9 for a
    healthy system. A slow decline followed by a jump after rain is the soiling signature.
  - data completeness (share of expected daytime samples present)

It also downloads daily rain from the Open-Meteo archive API (cached as JSON in
data/cache/openmeteo/) to put next to the PR, so we can see whether PR jumps after rain.

Outputs: data/interim/samples/<system_id>_daily.parquet

Usage (from the repo root):
    uv run python scripts/download_history_sample.py
"""

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yaml

# Scripts in the same folder are importable when run as `python scripts/<name>.py`.
from download_sample_week import download_days, load_metrics, pivot_wide

OUT_DIR = Path("data/interim/samples")
CACHE_DIR = Path("data/cache/openmeteo")
MONTHS_CACHE = Path("data/interim/pvdaq_data_months.json")
OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
SAMPLE_EVERY_DAYS = 7
TEMP_COEFF_PER_C = -0.004  # typical crystalline-silicon power temperature coefficient

SITES_YAML = Path("configs/sites.yaml")


def local_clock(site: dict) -> str:
    """Time zone that `measured_on` is written in, for rebuilding missing UTC timestamps.

    Systems with local_time_dst: false use standard time all year, e.g. Denver -> UTC-7,
    which is 'Etc/GMT+7' (the sign in Etc/ zone names is reversed).
    """
    if site["local_time_dst"]:
        return site["timezone"]
    january = datetime(2019, 1, 15, tzinfo=ZoneInfo(site["timezone"]))
    offset_h = int(january.utcoffset().total_seconds() // 3600)
    return f"Etc/GMT{-offset_h:+d}"


def load_systems() -> dict[int, dict]:
    """The chosen PVDAQ systems from configs/sites.yaml, keyed by system id."""
    sites = yaml.safe_load(SITES_YAML.read_text(encoding="utf-8"))["pvdaq_systems"]
    return {
        s["system_id"]: {
            "ac": s["metrics"]["ac_power"],  # summed: system total
            "poa": s["metrics"]["poa_irradiance"],
            "module_temp": s["metrics"]["module_temp"],
            "capacity_kw": s["capacity_kwp"],
            "lat": s["latitude"],
            "lon": s["longitude"],
            "local_tz": local_clock(s),
        }
        for s in sites
    }


def sample_days(system_id: int) -> list[date]:
    """One day per week between the system's first and last data month."""
    months = json.loads(MONTHS_CACHE.read_text())[str(system_id)]
    months = [m for m in months if m >= "1990"]  # drop bogus folders such as year=1822
    start = date.fromisoformat(f"{months[0]}-01")
    end = date.fromisoformat(f"{months[-1]}-28")
    days, day = [], start
    while day <= end:
        days.append(day)
        day += timedelta(days=SAMPLE_EVERY_DAYS)
    return days


def column_for(wide: pd.DataFrame, metric_id: int) -> str | None:
    return next((c for c in wide.columns if c.endswith(f"__{metric_id}")), None)


def daily_summary(wide: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Daily energy, insolation, PR and completeness from wide data with a UTC index."""
    ac_cols = [column_for(wide, m) for m in cfg["ac"]]
    poa_col = column_for(wide, cfg["poa"])
    if poa_col is None or any(c is None for c in ac_cols):
        return pd.DataFrame()
    tmod_cols = [c for c in (column_for(wide, m) for m in cfg["module_temp"]) if c]
    frame = pd.DataFrame(
        {
            "ac_w": wide[ac_cols].sum(axis=1, min_count=len(ac_cols)).clip(lower=0),
            "poa_wm2": wide[poa_col].clip(lower=0),
            # Faulty sensors report impossible values (1403: 450-700 degC); drop them.
            "tmod_c": wide[tmod_cols]
            .where(wide[tmod_cols].apply(lambda c: c.between(-40, 90)))
            .mean(axis=1)
            if tmod_cols
            else float("nan"),
        }
    )
    # Group by the *local solar* day: shifting by longitude/15 hours keeps a whole
    # daylight period in one group (a UTC day would cut US afternoons in two).
    solar_day = pd.Index((frame.index + pd.Timedelta(hours=cfg["lon"] / 15)).date)
    # The logging interval changes over the years (e.g. 15 min early on, 1 min later),
    # so the step used to turn power into energy is measured day by day.
    step = frame.index.to_series().diff().dt.total_seconds().div(3600)
    step_h = step.groupby(solar_day).median()
    daylight = frame["poa_wm2"] > 20
    grouped = frame.groupby(solar_day)
    out = pd.DataFrame(
        {
            "energy_kwh": grouped["ac_w"].sum() * step_h / 1000,
            "insolation_kwh_m2": grouped["poa_wm2"].sum() * step_h / 1000,
            "daylight_points": daylight.groupby(solar_day).sum(),
            # Share of the day's timestamps present, given that day's interval.
            "timestamp_coverage": grouped.size() / (24 / step_h),
            "missing_ac_share": frame["ac_w"].isna().groupby(solar_day).mean(),
            "interval_min": step_h * 60,
            # Irradiance-weighted module temperature: the temperature when it matters.
            "tmod_weighted_c": (frame["tmod_c"] * frame["poa_wm2"]).groupby(solar_day).sum()
            / frame["poa_wm2"].where(frame["tmod_c"].notna()).groupby(solar_day).sum(),
        }
    )
    out["pr"] = out["energy_kwh"] / (out["insolation_kwh_m2"] * cfg["capacity_kw"])
    # Temperature-corrected PR: remove the efficiency loss from hot modules, so a
    # seasonal (temperature) cycle is not mistaken for soiling. -0.4 %/degC is a typical
    # crystalline-silicon power coefficient.
    out["pr_temp_corrected"] = out["pr"] / (1 + TEMP_COEFF_PER_C * (out["tmod_weighted_c"] - 25))
    out.index = pd.to_datetime(out.index)
    out.index.name = "solar_date"
    return out


def fetch_daily_rain(lat: float, lon: float, start: date, end: date) -> pd.Series:
    """Daily rain (mm) from the Open-Meteo archive API, cached on disk."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"rain_{lat:.4f}_{lon:.4f}_{start}_{end}.json"
    if cache.exists():
        payload = json.loads(cache.read_text())
    else:
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "daily": "precipitation_sum",
            "timezone": "UTC",
        }
        response = requests.get(OPEN_METEO_ARCHIVE, params=params, timeout=60)
        response.raise_for_status()
        payload = response.json()
        cache.write_text(json.dumps(payload))
    daily = payload["daily"]
    return pd.Series(
        daily["precipitation_sum"], index=pd.to_datetime(daily["time"]), name="rain_mm"
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics()
    for system_id, cfg in load_systems().items():
        days = sample_days(system_id)
        print(f"[{system_id}] downloading {len(days)} sample days ({days[0]} to {days[-1]})...")
        long = download_days(system_id, days)
        if long.empty:
            print("  no data")
            continue
        daily = daily_summary(pivot_wide(long, metrics, cfg["local_tz"]), cfg)
        # Keep only the sampled days (the solar-day shift can create partial neighbours).
        daily = daily[daily["daylight_points"] > 0]
        daily = daily[daily.index.isin(pd.to_datetime(days))]
        rain = fetch_daily_rain(cfg["lat"], cfg["lon"], days[0], days[-1])
        daily["rain_mm"] = rain.reindex(daily.index)
        # Rain over the week before each sample day: did the panels get washed?
        daily["rain_prev_7d_mm"] = [
            rain.loc[d - pd.Timedelta(days=7) : d].sum() for d in daily.index
        ]
        daily.to_parquet(OUT_DIR / f"{system_id}_daily.parquet")
        pr = daily["pr"]
        print(
            f"  {len(daily)} days with data; PR median {pr.median():.3f}, "
            f"5-95% [{pr.quantile(0.05):.3f}, {pr.quantile(0.95):.3f}]"
        )


if __name__ == "__main__":
    main()
