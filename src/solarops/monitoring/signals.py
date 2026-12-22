"""Performance-ratio signals: measured power / expected power.

Everything in Phase 4 reads this signal. A healthy system sits near 1.0; problems bend
it in recognizable ways (to ~0, a step down, a slow slide, a dip at some hours).

Only hours with enough expected power are used: at dawn, dusk or under heavy cloud,
both numbers are small and their ratio is noise.
"""

from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from solarops.config import CONFIG_DIR, Site, data_path, models_dir


@lru_cache
def load_monitoring_config(path: Path = CONFIG_DIR / "monitoring.yaml") -> dict[str, Any]:
    """Monitoring settings (configs/monitoring.yaml)."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_expected(site_id: str, feature_set: str) -> pd.DataFrame:
    """Out-of-fold predictions of the performance model (Phase 3): one row per daytime hour,
    columns actual, model (expected), physics, clearsky, is_valid. Power per kWp."""
    path = models_dir() / f"{site_id}_performance_{feature_set}_oof.parquet"
    df = pd.read_parquet(path)
    return df.rename(columns={"model": "expected"})


def usable_hours(pred: pd.DataFrame) -> pd.DataFrame:
    """Hours with a measurement and enough expected power for a meaningful ratio."""
    cfg = load_monitoring_config()["signals"]
    keep = pred["actual"].notna() & (pred["expected"] >= cfg["min_expected_kw_per_kwp"])
    return pred[keep]


def local_dates(index: pd.DatetimeIndex, site: Site) -> pd.Index:
    """Local calendar date of each hour (hour labels are bin ends, so use the middle)."""
    return pd.Index((index - pd.Timedelta(minutes=30)).tz_convert(site.timezone).date, name="date")


def local_hours(index: pd.DatetimeIndex, site: Site) -> pd.Index:
    """Local clock hour (start of the bin) of each hour."""
    return pd.Index((index - pd.Timedelta(minutes=30)).tz_convert(site.timezone).hour, name="hour")


def daily_signal(pred: pd.DataFrame, site: Site) -> pd.DataFrame:
    """One row per local day: energies (per kWp), ratio = actual / expected, hours used,
    and whether the day was clear (expected close to the clear-sky energy).

    The index is a complete daily DatetimeIndex: days without usable hours are NaN.
    """
    cfg = load_monitoring_config()["signals"]
    hours = usable_hours(pred)
    dates = local_dates(hours.index, site)
    daily = hours.groupby(dates).agg(
        actual=("actual", "sum"),
        expected=("expected", "sum"),
        clearsky=("clearsky", "sum"),
        hours=("actual", "size"),
    )
    daily = daily[daily["hours"] >= cfg["min_hours_per_day"]]
    daily.index = pd.DatetimeIndex(daily.index, name="date")
    daily["ratio"] = daily["actual"] / daily["expected"]
    daily["clear"] = daily["expected"] >= cfg["clear_day_min_ratio"] * daily["clearsky"]
    if daily.empty:
        return daily
    return daily.asfreq("D")


def hourly_ratio_table(pred: pd.DataFrame, site: Site) -> pd.DataFrame:
    """Ratio per local day (rows) and local hour (columns), from usable hours."""
    hours = usable_hours(pred)
    table = pd.DataFrame(
        {
            "date": pd.DatetimeIndex(local_dates(hours.index, site)),
            "hour": local_hours(hours.index, site),
            "ratio": (hours["actual"] / hours["expected"]).to_numpy(),
        }
    )
    return table.pivot_table(index="date", columns="hour", values="ratio", aggfunc="mean")


def daily_weather(site: Site) -> pd.DataFrame:
    """Observed daily rain and snowfall per local day (from data/processed/<site>.parquet):
    precip_mm, snowfall_cm."""
    df = pd.read_parquet(
        data_path("processed") / f"{site.id}.parquet", columns=["precip_mm", "snowfall_cm"]
    )
    daily = df.groupby(local_dates(df.index, site)).sum(min_count=1)
    daily.index = pd.DatetimeIndex(daily.index, name="date")
    return daily
