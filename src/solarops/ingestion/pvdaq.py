"""Download NREL PVDAQ production data and turn it into a clean-ready 15-minute table.

PVDAQ stores one parquet file per system and day, in *long* format:
    measured_on (local time), utc_measured_on, metric_id, value
This module:
  1. downloads daily files from the public S3 bucket, in parallel, cached on disk
  2. rebuilds UTC where `utc_measured_on` is empty (seen on older days)
  3. pivots to wide format (one column per metric id)
  4. maps metric ids to standard columns (ac_power_w, poa_wm2, module_temp_c, ...)
  5. resamples to 15 minutes, keeping a bin only if enough samples are present

It works month by month, so years of 1-minute data never sit in memory at once.
"""

import io
import json
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from functools import lru_cache

import boto3
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ResponseStreamingError

from solarops.config import Site, data_path, load_settings

STANDARD_COLUMNS = ["ac_power_w", "poa_wm2", "module_temp_c", "ambient_temp_c"]


@lru_cache
def _s3():
    cfg = load_settings()["pvdaq"]
    return boto3.client("s3", region_name=cfg["region"], config=Config(signature_version=UNSIGNED))


def _bucket() -> str:
    return load_settings()["pvdaq"]["bucket"]


def _system_prefix(system_id: int) -> str:
    return f"{load_settings()['pvdaq']['data_prefix']}system_id={system_id}/"


def _subfolders(prefix: str) -> list[str]:
    names: list[str] = []
    for page in (
        _s3()
        .get_paginator("list_objects_v2")
        .paginate(Bucket=_bucket(), Prefix=prefix, Delimiter="/")
    ):
        names += [p["Prefix"][len(prefix) :].rstrip("/") for p in page.get("CommonPrefixes", [])]
    return names


def available_months(system_id: int, refresh: bool = False) -> list[str]:
    """Months ('YYYY-MM') with data in S3, cached in data/cache/pvdaq_months/."""
    cache = data_path("cache") / "pvdaq_months" / f"{system_id}.json"
    if cache.exists() and not refresh:
        return json.loads(cache.read_text())
    base = _system_prefix(system_id)
    months = []
    for year in _subfolders(base):
        for month in _subfolders(f"{base}{year}/"):
            y, m = int(year.split("=")[1]), int(month.split("=")[1])
            if y >= 1990:  # some systems have bogus folders such as year=1822
                months.append(f"{y}-{m:02d}")
    months.sort()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(months))
    return months


def _day_cache(system_id: int, day: date):
    folder = data_path("raw") / "pvdaq" / "pvdata" / str(system_id)
    return folder / f"{day.isoformat()}.parquet", folder / f"{day.isoformat()}.none"


def download_day(system_id: int, day: date) -> pd.DataFrame | None:
    """One day of long-format data from the cache or S3; None if the day has no file.

    Days without data get an empty '.none' marker, so they are not listed again.
    """
    path, none_marker = _day_cache(system_id, day)
    if path.exists():
        return pd.read_parquet(path)
    if none_marker.exists():
        return None
    prefix = f"{_system_prefix(system_id)}year={day.year}/month={day.month}/day={day.day}/"
    listing = _s3().list_objects_v2(Bucket=_bucket(), Prefix=prefix)
    keys = [o["Key"] for o in listing.get("Contents", []) if o["Key"].endswith(".parquet")]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not keys:
        none_marker.touch()
        return None
    parts = [pd.read_parquet(io.BytesIO(_read_object(k))) for k in keys]
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(path)
    return df


def _read_object(key: str, attempts: int = 5) -> bytes:
    """Read one S3 object, retrying when the connection drops mid-download.

    botocore retries failed requests, but not a stream that breaks while being read
    (IncompleteRead), which happens on long downloads.
    """
    for attempt in range(1, attempts + 1):
        try:
            return _s3().get_object(Bucket=_bucket(), Key=key)["Body"].read()
        except (ResponseStreamingError, ConnectionError) as error:
            if attempt == attempts:
                raise
            print(f"  retry {attempt} for {key}: {error}")
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def download_days(system_id: int, days: Iterable[date]) -> pd.DataFrame:
    """Several days in parallel, concatenated (empty frame if none have data)."""
    workers = load_settings()["pvdaq"]["download_workers"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = [p for p in pool.map(lambda d: download_day(system_id, d), days) if p is not None]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def to_utc(long: pd.DataFrame, local_clock: str, from_local: bool = False) -> pd.Series:
    """UTC timestamps: `utc_measured_on`, rebuilt from `measured_on` where it is empty.

    `local_clock` is the zone the local times are written in (Site.local_clock). Local
    times that are ambiguous or do not exist (DST changes) become NaT and are dropped.
    With `from_local=True` the source UTC column is ignored entirely (it is wrong for
    some systems, see `utc_from_local` in sites.yaml).
    """
    utc = pd.to_datetime(long["utc_measured_on"]).dt.tz_localize("UTC")
    if from_local:
        utc = pd.Series(pd.NaT, index=long.index, dtype="datetime64[ns, UTC]")
    missing = utc.isna()
    if missing.any():
        local = pd.to_datetime(long.loc[missing, "measured_on"])
        rebuilt = local.dt.tz_localize(local_clock, ambiguous="NaT", nonexistent="NaT")
        utc = utc.copy()
        utc[missing] = rebuilt.dt.tz_convert("UTC")
    return utc


def pivot_wide(long: pd.DataFrame, local_clock: str, from_local: bool = False) -> pd.DataFrame:
    """Long -> wide: one column per metric id, UTC index. Duplicates are averaged."""
    frame = long.assign(utc=to_utc(long, local_clock, from_local))
    frame = frame[frame["utc"].notna()]
    wide = frame.pivot_table(index="utc", columns="metric_id", values="value", aggfunc="mean")
    wide.columns = [int(c) for c in wide.columns]
    wide.columns.name = None
    wide.index.name = "time"
    return wide.sort_index()


def _ids(value: int | list[int] | None) -> list[int]:
    if value is None:
        return []
    return [int(v) for v in value] if isinstance(value, list) else [int(value)]


def _mean_in_range(wide: pd.DataFrame, ids: list[int], low: float, high: float) -> pd.Series:
    """Average of several sensors, ignoring physically impossible readings."""
    cols = [i for i in ids if i in wide.columns]
    if not cols:
        return pd.Series(float("nan"), index=wide.index)
    values = wide[cols]
    return values.where((values >= low) & (values <= high)).mean(axis=1)


def standardize(wide: pd.DataFrame, site: Site) -> pd.DataFrame:
    """Map metric ids to the standard columns, using the ids in sites.yaml.

    AC power is the sum of the listed metrics (inverters) and is missing if any of them
    is missing. Temperatures are averaged over the listed sensors, skipping impossible
    values (a broken sensor must not spoil the average).
    """
    cleaning = load_settings()["cleaning"]
    ac_ids = _ids(site.metrics.get("ac_power"))
    present = [i for i in ac_ids if i in wide.columns]
    ac = (
        wide[present].sum(axis=1, min_count=len(ac_ids))
        if len(present) == len(ac_ids)
        else pd.Series(float("nan"), index=wide.index)
    )
    poa_ids = _ids(site.metrics.get("poa_irradiance"))
    poa = wide[poa_ids[0]] if poa_ids and poa_ids[0] in wide.columns else float("nan")
    return pd.DataFrame(
        {
            "ac_power_w": ac,
            "poa_wm2": poa,
            "module_temp_c": _mean_in_range(
                wide, _ids(site.metrics.get("module_temp")), *cleaning["module_temp_range_c"]
            ),
            "ambient_temp_c": _mean_in_range(
                wide, _ids(site.metrics.get("ambient_temp")), *cleaning["ambient_temp_range_c"]
            ),
        },
        index=wide.index,
    )


def resample_mean(df: pd.DataFrame, freq: str, min_coverage: float) -> pd.DataFrame:
    """Average into fixed bins labelled by their END time (like Open-Meteo hourly data).

    A value is kept only if at least `min_coverage` of the samples expected in its bin
    are present. The expected count uses the data's own interval, measured per bin,
    because the logging interval can change over the years.
    """
    if df.empty:
        return df
    step_s = df.index.to_series().diff().dt.total_seconds()
    bins = {"rule": freq, "label": "right", "closed": "right"}
    native_step = step_s.resample(**bins).median()
    expected = pd.Timedelta(freq).total_seconds() / native_step
    means = df.resample(**bins).mean()
    counts = df.resample(**bins).count()
    coverage = counts.div(expected, axis=0).clip(upper=1)
    return means.where(coverage >= min_coverage)


def month_days(month: str) -> list[date]:
    first = date.fromisoformat(f"{month}-01")
    nxt = (first.replace(day=28) + timedelta(days=4)).replace(day=1)
    return [first + timedelta(days=i) for i in range((nxt - first).days)]


def needed_metric_ids(site: Site) -> set[int]:
    keys = ["ac_power", "poa_irradiance", "module_temp", "ambient_temp"]
    return {i for k in keys for i in _ids(site.metrics.get(k))}


def load_month(site: Site, month: str, freq: str, min_coverage: float) -> pd.DataFrame:
    """Download one month, keep the needed metrics, standardize and resample."""
    assert site.system_id is not None
    long = download_days(site.system_id, month_days(month))
    if long.empty:
        return pd.DataFrame(columns=STANDARD_COLUMNS)
    long = long[long["metric_id"].isin(needed_metric_ids(site))]
    wide = pivot_wide(long, site.local_clock, site.utc_from_local)
    return resample_mean(standardize(wide, site), freq, min_coverage)


def load_site(
    site: Site,
    start: str | None = None,
    end: str | None = None,
    progress: bool = True,
) -> pd.DataFrame:
    """Whole period (months 'YYYY-MM', inclusive) of a PVDAQ site at the interim frequency."""
    assert site.system_id is not None
    cfg = load_settings()["resample"]
    months = [
        m
        for m in available_months(site.system_id)
        if (start is None or m >= start) and (end is None or m <= end)
    ]
    parts = []
    for i, month in enumerate(months, 1):
        parts.append(load_month(site, month, cfg["interim_freq"], cfg["min_coverage"]))
        if progress and (i % 12 == 0 or i == len(months)):
            print(f"  {site.id}: {i}/{len(months)} months")
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=STANDARD_COLUMNS)
    df = pd.concat(parts)
    # Daily files split at local midnight, so the bin at a month boundary can appear in
    # both months (each partial). It is a night-time bin for US sites: keep one copy.
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df[STANDARD_COLUMNS].astype("float64")
