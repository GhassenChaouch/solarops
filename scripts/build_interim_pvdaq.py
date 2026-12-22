"""Download the full history of the PVDAQ sites and save 15-minute interim tables.

Writes data/interim/<site_id>_15min.parquet. Daily raw files are cached in
data/raw/pvdaq/pvdata/, so a second run only reads from disk.

Usage (from the repo root):
    uv run python scripts/build_interim_pvdaq.py                 # all PVDAQ sites
    uv run python scripts/build_interim_pvdaq.py pvdaq_1423      # one site
"""

import sys
import time

from solarops.config import data_path, load_sites
from solarops.ingestion.pvdaq import load_site


def main() -> None:
    pvdaq_sites = [s for s in load_sites().values() if s.kind == "pvdaq"]
    wanted = sys.argv[1:] or [s.id for s in pvdaq_sites]
    out_dir = data_path("interim")
    out_dir.mkdir(parents=True, exist_ok=True)
    for site in pvdaq_sites:
        if site.id not in wanted:
            continue
        started = time.time()
        print(f"{site.id}: loading {site.data_start} to {site.data_end}", flush=True)
        df = load_site(site)
        path = out_dir / f"{site.id}_15min.parquet"
        df.to_parquet(path)
        print(
            f"{site.id}: {len(df)} rows, {df['ac_power_w'].notna().mean():.1%} with AC power, "
            f"saved {path.name} in {time.time() - started:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
