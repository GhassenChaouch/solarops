"""Day 1 - step 4: look at the 2023 Solar Data Prize sites in PVDAQ.

These are larger commercial sites, stored differently from the main PVDAQ systems:
one folder per site with data/ (big CSV files) and metadata/ (a JSON file).

For each site this script:
  - lists every file with its size
  - downloads the small metadata JSON files to data/raw/pvdaq/data_prize/<site>/
  - reads only the first few KB of each data CSV (an S3 range request) to show the
    columns and the first timestamp, without downloading hundreds of MB

Usage (from the repo root):
    uv run python scripts/explore_data_prize_sites.py
"""

import io
import json
import re
from pathlib import Path

import boto3
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config

BUCKET = "oedi-data-lake"
PREFIX = "pvdaq/2023-solar-data-prize/"
SITES = ["2105_OEDI", "2107_OEDI", "7333_OEDI", "7333_5_min_OEDI", "9068_OEDI", "9069_OEDI"]
OUT_DIR = Path("data/raw/pvdaq/data_prize")
PEEK_BYTES = 16_000

s3 = boto3.client("s3", region_name="us-west-2", config=Config(signature_version=UNSIGNED))


def list_files(prefix: str) -> list[tuple[str, int]]:
    """All (key, size) pairs under a prefix, recursively, skipping folder markers."""
    files: list[tuple[str, int]] = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
        files += [(o["Key"], o["Size"]) for o in page.get("Contents", []) if o["Size"] > 0]
    return files


def group_files(files: list[tuple[str, int]]) -> dict[str, list[tuple[str, int]]]:
    """Group files whose names differ only by digits (dates, tag group numbers).

    Site 7333 has thousands of monthly files; one line per group keeps the output readable.
    """
    groups: dict[str, list[tuple[str, int]]] = {}
    for key, size in files:
        kind = re.sub(r"\d+", "#", key.split("/", 3)[-1])
        groups.setdefault(kind, []).append((key, size))
    return groups


def peek_csv(key: str) -> pd.DataFrame:
    """Read the first rows of a big CSV with a byte-range request."""
    body = s3.get_object(Bucket=BUCKET, Key=key, Range=f"bytes=0-{PEEK_BYTES}")["Body"].read()
    text = body.decode("utf-8", errors="replace").rsplit("\n", 1)[0]  # drop the cut-off line
    return pd.read_csv(io.StringIO(text))


def summarise_metadata(path: Path) -> None:
    """Print the main fields of a site metadata JSON (its layout differs per site)."""
    meta = json.loads(path.read_text())
    print(f"  metadata keys: {list(meta)}")
    for section in ("Site", "System", "site", "system"):
        if section in meta and isinstance(meta[section], dict):
            fields = {k: v for k, v in meta[section].items() if not isinstance(v, dict | list)}
            print(f"  {section}: {json.dumps(fields)[:600]}")


def main() -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    for site in SITES:
        files = list_files(f"{PREFIX}{site}/")
        total_mb = sum(size for _, size in files) / 1e6
        print(f"\n{'=' * 90}\n{site}: {len(files)} files, {total_mb:.0f} MB")
        groups = group_files(files)
        for kind, members in groups.items():
            mb = sum(size for _, size in members) / 1e6
            print(f"  {len(members):5d} files {mb:9.1f} MB  {kind}")

        for key, _ in files:
            if "/metadata/" in key and key.endswith(".json"):
                local = OUT_DIR / site / Path(key).name
                local.parent.mkdir(parents=True, exist_ok=True)
                if not local.exists():
                    s3.download_file(BUCKET, key, str(local))
                summarise_metadata(local)

        for kind, members in groups.items():
            if kind.endswith(".csv"):
                key = members[0][0]  # one example file per group is enough
                head = peek_csv(key)
                print(f"\n  {kind} (e.g. {Path(key).name}): {head.shape[1]} columns")
                more = " ..." if head.shape[1] > 12 else ""
                print(f"    columns: {list(head.columns)[:12]}{more}")
                if head.empty:  # very wide file: the peek only reached the header
                    print("    first row: (header longer than the peek)")
                else:
                    print(f"    first row: {head.iloc[0, :4].to_dict()}")


if __name__ == "__main__":
    main()
