"""Day 1 - step 1: discover how PVDAQ is organized in the public OEDI bucket.

No AWS account or keys needed: the bucket is public, so requests are unsigned.

Usage (from the repo root):
    uv run python scripts/explore_pvdaq_bucket.py                      # top level of pvdaq/
    uv run python scripts/explore_pvdaq_bucket.py pvdaq/parquet/       # go one level deeper
"""

import sys

import boto3
from botocore import UNSIGNED
from botocore.config import Config

BUCKET = "oedi-data-lake"
MAX_SHOWN = 50

s3 = boto3.client("s3", region_name="us-west-2", config=Config(signature_version=UNSIGNED))


def list_level(prefix: str) -> tuple[list[str], list[tuple[str, int]], bool]:
    """Return the sub-folders and files directly under `prefix` (one level only)."""
    folders: list[str] = []
    files: list[tuple[str, int]] = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix, Delimiter="/"):
        folders += [p["Prefix"] for p in page.get("CommonPrefixes", [])]
        files += [(o["Key"], o["Size"]) for o in page.get("Contents", [])]
        if len(folders) + len(files) > MAX_SHOWN:
            return folders, files, True
    return folders, files, False


def show(prefix: str) -> None:
    folders, files, truncated = list_level(prefix)
    print(f"\n=== s3://{BUCKET}/{prefix} ===")
    for folder in folders[:MAX_SHOWN]:
        print(f"  [dir]  {folder}")
    for key, size in files[:MAX_SHOWN]:
        print(f"  [file] {key}  ({size / 1e6:.2f} MB)")
    if not folders and not files:
        print("  (empty - check the prefix, it must end with '/')")
    if truncated:
        print(f"  ... more than {MAX_SHOWN} entries, only the first ones are shown")


if __name__ == "__main__":
    for prefix in sys.argv[1:] or ["pvdaq/"]:
        show(prefix)
