"""Day 1 - step 5: download one sample week per candidate system and check data quality.

For each candidate system this script:
  1. downloads the daily parquet files for a summer week, plus two winter days (to check
     whether `measured_on` follows daylight saving time), caching them in
     data/raw/pvdaq/samples/<system_id>/
  2. pivots the long format (one row per metric and timestamp) to wide format (one column
     per sensor), with a UTC index
  3. prints and saves quality checks:
       - sampling interval
       - offset between measured_on and utc_measured_on (summer vs winter)
       - for each AC power metric: units, peak, peak / capacity (is `system.power` kW?)
       - AC power at night (sun below the horizon, from pvlib)
       - gaps (missing timestamps during the week)
       - possible clipping (share of daytime points close to the weekly peak)

Wide samples are saved to data/interim/samples/<system_id>_week.parquet for the notebook.
Checks go to data/interim/sample_week_checks.csv.

Usage (from the repo root):
    uv run python scripts/download_sample_week.py                 # default candidates
    uv run python scripts/download_sample_week.py 1423 1367       # chosen systems
"""

import io
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import boto3
import pandas as pd
import pvlib
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ClientError

BUCKET = "oedi-data-lake"
DATA_PREFIX = "pvdaq/parquet/pvdata/"
RAW_DIR = Path("data/raw/pvdaq/samples")
OUT_DIR = Path("data/interim/samples")
CHECKS_CSV = Path("data/interim/sample_week_checks.csv")
CANDIDATES_CSV = Path("data/interim/pvdaq_candidates.csv")
METRICS_DIR = Path("data/raw/pvdaq/metadata/metrics")

# Mix of hot-desert sites (Las Vegas / Henderson, NV: closest climate to southern Tunisia)
# and long-running NREL test systems in Golden, CO.
DEFAULT_SYSTEMS = [1423, 1367, 1418, 34, 1276, 50, 4, 1283]
SUMMER_WEEK_START = date(2019, 7, 8)  # all default systems have data in July 2019
WINTER_DAYS = [date(2019, 1, 15), date(2019, 1, 16)]
CLIP_TOLERANCE = 0.01  # points within 1% of the weekly peak count as "at the peak"

s3 = boto3.client("s3", region_name="us-west-2", config=Config(signature_version=UNSIGNED))


def day_key_prefix(system_id: int, day: date) -> str:
    return f"{DATA_PREFIX}system_id={system_id}/year={day.year}/month={day.month}/day={day.day}/"


def download_day(system_id: int, day: date) -> pd.DataFrame | None:
    """One day of long-format data, from the local cache or S3. None if there is no file."""
    local = RAW_DIR / str(system_id) / f"{day.isoformat()}.parquet"
    if local.exists():
        return pd.read_parquet(local)
    listing = s3.list_objects_v2(Bucket=BUCKET, Prefix=day_key_prefix(system_id, day))
    keys = [o["Key"] for o in listing.get("Contents", []) if o["Key"].endswith(".parquet")]
    if not keys:
        return None
    parts = []
    for key in keys:  # usually one file per day
        try:
            body = s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()
        except ClientError as err:
            print(f"  could not read {key}: {err}")
            continue
        parts.append(pd.read_parquet(io.BytesIO(body)))
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True)
    local.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(local)
    return df


def download_days(system_id: int, days: list[date]) -> pd.DataFrame:
    """Several days in parallel, concatenated (empty DataFrame if none exist)."""
    with ThreadPoolExecutor(max_workers=8) as pool:
        parts = [p for p in pool.map(lambda d: download_day(system_id, d), days) if p is not None]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def load_metrics() -> pd.DataFrame:
    files = sorted(METRICS_DIR.glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def to_utc(long: pd.DataFrame, local_tz: str | None) -> pd.Series:
    """UTC timestamps from `utc_measured_on`, rebuilt from `measured_on` where missing.

    Some older days have `utc_measured_on` entirely empty. Then local time is converted
    with the system's local clock: an IANA zone (follows DST) or a fixed offset such as
    'Etc/GMT+7' (= UTC-7 all year). Ambiguous / non-existent DST hours become NaT.
    """
    utc = pd.to_datetime(long["utc_measured_on"]).dt.tz_localize("UTC")
    missing = utc.isna()
    if missing.any() and local_tz is not None:
        local = pd.to_datetime(long.loc[missing, "measured_on"])
        rebuilt = local.dt.tz_localize(local_tz, ambiguous="NaT", nonexistent="NaT")
        utc[missing] = rebuilt.dt.tz_convert("UTC")
    return utc


def pivot_wide(
    long: pd.DataFrame, metrics: pd.DataFrame, local_tz: str | None = None
) -> pd.DataFrame:
    """Long -> wide: one column per metric named '<sensor_name>__<metric_id>', UTC index."""
    names = metrics.set_index("metric_id")["sensor_name"]
    long = long.assign(
        column=long["metric_id"].map(lambda m: f"{names.get(m, 'unknown')}__{m}"),
        utc=to_utc(long, local_tz),
    )
    long = long[long["utc"].notna()]
    # pivot_table averages duplicates (same metric and timestamp), which do occur.
    wide = long.pivot_table(index="utc", columns="column", values="value", aggfunc="mean")
    wide.columns.name = None
    return wide.sort_index()


def local_offsets(long: pd.DataFrame) -> list[float]:
    """Distinct offsets (hours) between measured_on and utc_measured_on."""
    delta = pd.to_datetime(long["measured_on"]) - pd.to_datetime(long["utc_measured_on"])
    return sorted((delta.dt.total_seconds() / 3600).round(2).unique().tolist())


def check_system(system_id: int, info: pd.Series, metrics: pd.DataFrame) -> list[dict]:
    """Download the samples for one system and return one check row per AC power metric."""
    week = [SUMMER_WEEK_START + timedelta(days=i) for i in range(7)]
    summer = download_days(system_id, week)
    winter = download_days(system_id, WINTER_DAYS)
    if summer.empty:
        print(f"\n[{system_id}] no data for the sample week")
        return [{"system_id": system_id, "note": "no data in sample week"}]

    wide = pivot_wide(summer, metrics)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wide.to_parquet(OUT_DIR / f"{system_id}_week.parquet")

    steps = wide.index.to_series().diff().dropna()
    interval_min = steps.median().total_seconds() / 60
    expected = pd.date_range(wide.index[0], wide.index[-1], freq=steps.median())
    missing_share = 1 - wide.index.nunique() / len(expected)

    # Sun position from pvlib: "night" means the sun is below the horizon.
    solpos = pvlib.solarposition.get_solarposition(wide.index, info["latitude"], info["longitude"])
    night = solpos["apparent_elevation"] < -1
    day = solpos["apparent_elevation"] > 10

    sys_metrics = metrics[metrics["system_id"] == system_id].set_index("metric_id")
    ac_ids = [int(m) for m in str(info["ac_power_metric_ids"]).split()]
    print(f"\n[{system_id}] {info['public_name']}  capacity={info['capacity_kw']} (unit?)")
    print(
        f"  {len(wide.columns)} sensors, interval {interval_min:.1f} min, "
        f"missing timestamps {missing_share:.1%}"
    )
    print(
        f"  measured_on - utc offsets: summer {local_offsets(summer)} h, "
        f"winter {local_offsets(winter) if not winter.empty else 'no data'} h"
    )

    rows = []
    for metric_id in ac_ids:
        col = next((c for c in wide.columns if c.endswith(f"__{metric_id}")), None)
        if col is None:
            continue
        series = wide[col]
        units = sys_metrics.loc[metric_id, "units"] if metric_id in sys_metrics.index else "?"
        peak = series.max()
        peak_kw = peak / 1000 if units == "W" else peak
        at_peak = (series[day] >= peak * (1 - CLIP_TOLERANCE)).mean() if peak > 0 else 0.0
        row = {
            "system_id": system_id,
            "metric": col,
            "units": units,
            "interval_min": interval_min,
            "missing_timestamps": round(missing_share, 4),
            "offset_summer_h": local_offsets(summer),
            "offset_winter_h": local_offsets(winter) if not winter.empty else None,
            "peak": peak,
            "peak_over_capacity": round(peak_kw / info["capacity_kw"], 3),
            "night_mean": round(series[night].mean(), 3),
            "night_min": series[night].min(),
            "night_max": series[night].max(),
            "missing_values_day": round(series[day].isna().mean(), 4),
            "daytime_share_at_peak": round(at_peak, 4),
        }
        rows.append(row)
        print(
            f"  {col:28s} {units:4s} peak={peak:10.1f}"
            f"  peak/capacity={row['peak_over_capacity']:6.3f}"
            f"  night mean={row['night_mean']:8.2f} [{row['night_min']}, {row['night_max']}]"
            f"  at-peak={at_peak:.1%}  missing(day)={row['missing_values_day']:.1%}"
        )
    return rows


def main() -> None:
    systems = [int(a) for a in sys.argv[1:]] or DEFAULT_SYSTEMS
    candidates = pd.read_csv(CANDIDATES_CSV).set_index("system_id")
    metrics = load_metrics()
    rows: list[dict] = []
    for system_id in systems:
        rows += check_system(system_id, candidates.loc[system_id], metrics)
    pd.DataFrame(rows).to_csv(CHECKS_CSV, index=False)
    print(f"\nWrote {CHECKS_CSV} and wide samples in {OUT_DIR}/")


if __name__ == "__main__":
    main()
