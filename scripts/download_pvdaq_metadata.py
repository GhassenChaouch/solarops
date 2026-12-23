"""Day 1 - step 2: download the PVDAQ metadata tables and print what is inside.

Downloads the small metadata tables from the public bucket (no AWS account needed)
into data/raw/pvdaq/metadata/<table>/, then prints each table's size, columns and a
few example rows, so we can decide which fields to use to pick systems.

Usage (from the repo root):
    uv run python scripts/download_pvdaq_metadata.py
"""

from pathlib import Path

import boto3
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config

BUCKET = "oedi-data-lake"
PREFIX = "pvdaq/parquet/"
TABLES = [
    "system",
    "site",
    "mount",
    "metrics",
    "inverters",
    "modules",
    "meters",
    "other-instruments",
]
OUT_DIR = Path("data/raw/pvdaq/metadata")
MAX_TABLE_MB = 100  # safety limit: metadata should be small, skip anything bigger

s3 = boto3.client("s3", region_name="us-west-2", config=Config(signature_version=UNSIGNED))

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_colwidth", 40)


def list_objects(prefix: str) -> list[tuple[str, int]]:
    """All files under a prefix (recursive)."""
    objects: list[tuple[str, int]] = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
        objects += [(o["Key"], o["Size"]) for o in page.get("Contents", [])]
    return objects


def download_table(table: str) -> Path | None:
    prefix = f"{PREFIX}{table}/"
    objects = [(k, s) for k, s in list_objects(prefix) if not k.endswith("/")]
    total_mb = sum(s for _, s in objects) / 1e6
    print(f"\n### {table}: {len(objects)} file(s), {total_mb:.2f} MB")
    if not objects:
        return None
    if total_mb > MAX_TABLE_MB:
        print(f"    skipped: bigger than {MAX_TABLE_MB} MB")
        return None
    table_dir = OUT_DIR / table
    for key, _ in objects:
        local = table_dir / key[len(prefix) :]
        local.parent.mkdir(parents=True, exist_ok=True)
        if not local.exists():  # cache: never download the same file twice
            s3.download_file(BUCKET, key, str(local))
    return table_dir


def read_table(table_dir: Path) -> pd.DataFrame:
    files = sorted(p for p in table_dir.rglob("*") if p.is_file())
    parquet_files = [p for p in files if p.suffix == ".parquet" or "." not in p.name]
    return pd.concat((pd.read_parquet(p) for p in parquet_files), ignore_index=True)


def main() -> None:
    for table in TABLES:
        table_dir = download_table(table)
        if table_dir is None:
            continue
        try:
            df = read_table(table_dir)
        except Exception as exc:  # show the problem but keep going with other tables
            print(f"    could not read: {exc}")
            continue
        print(f"    shape: {df.shape}")
        print("    columns and types:")
        for col, dtype in df.dtypes.items():
            print(f"      - {col}: {dtype}")
        print(df.head(3).to_string())


if __name__ == "__main__":
    main()
