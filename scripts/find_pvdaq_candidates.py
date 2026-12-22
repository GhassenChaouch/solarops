"""Day 1 - step 3: rank PVDAQ systems to find good candidates for SolarOps.

Reads the metadata downloaded by scripts/download_pvdaq_metadata.py, cleans it, finds the
real data period of each system by listing its S3 folders, scores each system, and writes
the ranking to data/interim/pvdaq_candidates.csv.

What makes a good candidate:
  - must have:  an AC power sensor
  - bonus:      POA irradiance, module / ambient temperature, a long history (months of data),
                known capacity and location
  - penalty:    tracking mount, several mounts (harder to model with one tilt/azimuth)

The S3 listing is cached in data/interim/pvdaq_data_months.json, so re-runs are fast.
Use --refresh to list S3 again.

Usage (from the repo root):
    uv run python scripts/find_pvdaq_candidates.py
    uv run python scripts/find_pvdaq_candidates.py --refresh
"""

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config

BUCKET = "oedi-data-lake"
DATA_PREFIX = "pvdaq/parquet/pvdata/"
META_DIR = Path("data/raw/pvdaq/metadata")
OUT_DIR = Path("data/interim")
MONTHS_CACHE = OUT_DIR / "pvdaq_data_months.json"
OUT_CSV = OUT_DIR / "pvdaq_candidates.csv"
PLACEHOLDER_DATE = "1960-01-01"

# Score weights. Kept simple on purpose: easy to explain, easy to change.
POINTS = {
    "poa": 3,  # needed for a good performance model and for soiling detection
    "module_temp": 2,  # cell temperature drives efficiency
    "ambient_temp": 1,
    "per_year": 1,  # up to MAX_YEAR_POINTS
    "known_capacity": 1,
    "tracking": -5,  # we assume fixed panels
    "multi_mount": -2,  # several orientations in one system
}
MAX_YEAR_POINTS = 6

s3 = boto3.client("s3", region_name="us-west-2", config=Config(signature_version=UNSIGNED))


def load_table(name: str) -> pd.DataFrame:
    """Read every parquet file of one metadata table into one DataFrame."""
    files = sorted((META_DIR / name).glob("*.parquet"))
    if not files:
        sys.exit(f"No files in {META_DIR / name}. Run scripts/download_pvdaq_metadata.py first.")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def to_number(series: pd.Series) -> pd.Series:
    """Numbers are stored as text, with empty strings for missing values."""
    return pd.to_numeric(series.replace("", None), errors="coerce")


def to_date(series: pd.Series) -> pd.Series:
    """Parse dates and treat the 1960-01-01 placeholder as missing."""
    dates = pd.to_datetime(series.replace("", None), errors="coerce")
    return dates.mask(dates.dt.strftime("%Y-%m-%d") == PLACEHOLDER_DATE)


def list_subfolders(prefix: str) -> list[str]:
    """Names of the folders directly under an S3 prefix."""
    names: list[str] = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix, Delimiter="/"):
        for p in page.get("CommonPrefixes", []):
            names.append(p["Prefix"][len(prefix) :].rstrip("/"))
    return names


def data_months(system_id: int) -> list[str]:
    """All 'YYYY-MM' months that have production data for one system."""
    base = f"{DATA_PREFIX}system_id={system_id}/"
    months: list[str] = []
    for year_folder in list_subfolders(base):  # e.g. 'year=2015'
        year = year_folder.split("=")[1]
        for month_folder in list_subfolders(f"{base}{year_folder}/"):  # e.g. 'month=7'
            months.append(f"{year}-{int(month_folder.split('=')[1]):02d}")
    return sorted(months)


def get_all_months(system_ids: list[int], refresh: bool) -> dict[int, list[str]]:
    """Data months per system, from the cache or by listing S3 in parallel."""
    if MONTHS_CACHE.exists() and not refresh:
        return {int(k): v for k, v in json.loads(MONTHS_CACHE.read_text()).items()}
    print(f"Listing S3 folders for {len(system_ids)} systems (cached afterwards)...")
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = dict(zip(system_ids, pool.map(data_months, system_ids), strict=True))
    MONTHS_CACHE.write_text(json.dumps({str(k): v for k, v in results.items()}, indent=1))
    return results


def sensor_flags(metrics: pd.DataFrame) -> pd.DataFrame:
    """One row per system: which key sensors it has, and their metric ids.

    `common_name` is used rather than `sensor_name`, because sensor names differ between
    systems (ac_power, W_avg, ...) while common names are standardised (AC power, ...).
    """
    wanted = {
        "ac_power": "AC power",
        "poa": "Irradiance POA",
        "module_temp": "Temperature module",
        "ambient_temp": "Temperature ambient",
        "ghi": "Irradiance GHI",
    }
    rows = []
    for system_id, group in metrics.groupby("system_id"):
        row: dict[str, object] = {"system_id": system_id, "n_metrics": len(group)}
        for key, common in wanted.items():
            ids = group.loc[group["common_name"] == common, "metric_id"].astype(int).tolist()
            row[f"has_{key}"] = bool(ids)
            row[f"{key}_metric_ids"] = " ".join(map(str, ids))
        rows.append(row)
    return pd.DataFrame(rows)


def mount_summary(mount: pd.DataFrame) -> pd.DataFrame:
    """One row per system: mount count, tracking, and the first mount's tilt/azimuth."""
    mount = mount.assign(tilt=to_number(mount["tilt"]), azimuth=to_number(mount["azimuth"]))
    return mount.groupby("system_id").agg(
        n_mounts=("mount_id", "count"),
        tracking=("tracking", lambda s: (s == "t").any()),
        tilt=("tilt", "first"),
        azimuth=("azimuth", "first"),
    )


def score(row: pd.Series) -> tuple[int, str]:
    """Score one system and explain the points in words."""
    if not row["has_ac_power"]:
        return -99, "no AC power sensor"
    if row["n_months"] == 0:
        return -99, "no production data in S3"
    points, reasons = 0, []
    for key in ("poa", "module_temp", "ambient_temp"):
        if row[f"has_{key}"]:
            points += POINTS[key]
            reasons.append(f"+{POINTS[key]} {key}")
    years = min(int(row["n_months"] // 12), MAX_YEAR_POINTS)
    points += years * POINTS["per_year"]
    reasons.append(f"+{years} history ({row['n_months']} months)")
    if pd.notna(row["capacity_kw"]):
        points += POINTS["known_capacity"]
        reasons.append("+1 capacity")
    if row["tracking"]:
        points += POINTS["tracking"]
        reasons.append(f"{POINTS['tracking']} tracking")
    if row["n_mounts"] > 1:
        points += POINTS["multi_mount"]
        reasons.append(f"{POINTS['multi_mount']} {row['n_mounts']} mounts")
    return points, ", ".join(reasons)


def build_candidates(refresh: bool = False) -> pd.DataFrame:
    """Join, clean and score every system. Returns the ranked table."""
    system = load_table("system")
    site = load_table("site")
    mount = load_table("mount")
    metrics = load_table("metrics")

    df = pd.DataFrame(
        {
            "system_id": system["system_id"].astype(int),
            "public_name": system["public_name"],
            # Unit not documented; checked against peak AC power in the sample week step.
            "capacity_kw": to_number(system["power"]),
            "started_on": to_date(system["started_on"]),
            "ended_on": to_date(system["ended_on"]),
            "disabled_in_comments": system["comments"].str.contains("DISABLED", na=False),
        }
    )
    site_cols = site.assign(
        latitude=to_number(site["latitude"]),
        longitude=to_number(site["longitude"]),
        elevation=to_number(site["elevation"]),
    )[["system_id", "latitude", "longitude", "elevation", "climate_type"]]
    df = df.merge(site_cols, on="system_id", how="left")
    df = df.merge(mount_summary(mount), on="system_id", how="left")
    df = df.merge(sensor_flags(metrics), on="system_id", how="left")
    flag_cols = [c for c in df.columns if c.startswith("has_")]
    df[flag_cols] = df[flag_cols].fillna(False).astype(bool)
    df["n_mounts"] = df["n_mounts"].fillna(0).astype(int)
    df["tracking"] = df["tracking"].fillna(False).astype(bool)

    months = get_all_months(df["system_id"].tolist(), refresh)
    df["n_months"] = df["system_id"].map(lambda i: len(months.get(i, [])))
    df["first_month"] = df["system_id"].map(lambda i: (months.get(i) or [None])[0])
    df["last_month"] = df["system_id"].map(lambda i: (months.get(i) or [None])[-1])

    scored = df.apply(score, axis=1, result_type="expand")
    df["score"], df["score_reasons"] = scored[0], scored[1]
    return df.sort_values(["score", "n_months"], ascending=False).reset_index(drop=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = build_candidates(refresh="--refresh" in sys.argv)
    df.to_csv(OUT_CSV, index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 45)
    usable = df[df["score"] > -99]
    print(f"\n{len(df)} systems, {len(usable)} usable (AC power + data in S3).")
    print(f"Wrote {OUT_CSV}\n")
    cols = [
        "system_id",
        "public_name",
        "score",
        "capacity_kw",
        "n_months",
        "first_month",
        "last_month",
        "tilt",
        "azimuth",
        "latitude",
        "longitude",
        "score_reasons",
    ]
    print(usable[cols].head(25).to_string(index=False))
    # Make sure placeholder-like names do not hide anything odd.
    odd = df["public_name"].fillna("").map(lambda n: bool(re.search(r"test|demo", n, re.I)))
    if odd.any():
        print(f"\nNote: {int(odd.sum())} systems have 'test'/'demo' in their name.")


if __name__ == "__main__":
    main()
