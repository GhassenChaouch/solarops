"""Read a 2023 Solar Data Prize site (here: 2107) into the same 15-minute table as PVDAQ.

Data Prize sites use wide CSV files (one per sensor group and period) instead of the
long-format daily parquet files. Differences handled here:
  - timestamps: older files have local time `measured_on`, the 2025 files have
    `utc_measured_on`
  - units: AC power in kW, ambient temperature in degrees F (from the site metadata)
  - each sensor group has its own interval (5 or 15 min), so each is resampled to
    15 minutes on its own before joining
"""

import pandas as pd

from solarops.config import Site, data_path, load_settings
from solarops.ingestion.pvdaq import STANDARD_COLUMNS, _bucket, _s3, resample_mean


def _site_folder(site: Site) -> str:
    return f"{load_settings()['pvdaq']['data_prize_prefix']}{site.system_id}_OEDI/data/"


def download_file(site: Site, name: str) -> pd.DataFrame:
    """One CSV file, cached in data/raw/pvdaq/data_prize/<system_id>_OEDI/data/."""
    local = data_path("raw") / "pvdaq" / "data_prize" / f"{site.system_id}_OEDI" / "data" / name
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        _s3().download_file(_bucket(), _site_folder(site) + name, str(local))
    return pd.read_csv(local)


def to_utc_index(df: pd.DataFrame, local_clock: str) -> pd.DataFrame:
    """Use `utc_measured_on` when the file has it, else localize `measured_on`."""
    if "utc_measured_on" in df.columns:
        index = pd.to_datetime(df["utc_measured_on"]).dt.tz_localize("UTC")
        df = df.drop(columns=["utc_measured_on"])
    else:
        local = pd.to_datetime(df["measured_on"])
        index = local.dt.tz_localize(local_clock, ambiguous="NaT", nonexistent="NaT").dt.tz_convert(
            "UTC"
        )
        df = df.drop(columns=["measured_on"])
    df.index = pd.DatetimeIndex(index, name="time")
    df = df[df.index.notna()]
    return df[~df.index.duplicated(keep="first")].sort_index()


def fahrenheit_to_celsius(values: pd.Series) -> pd.Series:
    return (values - 32) * 5 / 9


def read_group(site: Site, group: str, column: str) -> pd.Series:
    """One sensor (e.g. the meter AC power) over all of its files, as a UTC series."""
    parts = []
    for name in site.files[group]:
        raw = download_file(site, name)
        if column not in raw.columns:
            continue
        frame = to_utc_index(
            raw[[c for c in raw.columns if c in (column, "measured_on", "utc_measured_on")]],
            site.local_clock,
        )
        parts.append(pd.to_numeric(frame[column], errors="coerce"))
    series = pd.concat(parts).sort_index()
    return series[~series.index.duplicated(keep="first")]


def load_site(site: Site) -> pd.DataFrame:
    """15-minute table with the standard columns (module temperature is not measured)."""
    cfg = load_settings()["resample"]
    sensors = {
        "ac_power_w": read_group(site, "ac_power", site.columns["ac_power"]) * 1000,  # kW -> W
        "poa_wm2": read_group(site, "poa", site.columns["poa_irradiance"]),
        "ambient_temp_c": fahrenheit_to_celsius(
            read_group(site, "environment", site.columns["ambient_temp"])
        ),
    }
    resampled = [
        resample_mean(s.to_frame(name), cfg["interim_freq"], cfg["min_coverage"])
        for name, s in sensors.items()
    ]
    df = pd.concat(resampled, axis=1)
    df["module_temp_c"] = float("nan")
    return df[STANDARD_COLUMNS].astype("float64")
