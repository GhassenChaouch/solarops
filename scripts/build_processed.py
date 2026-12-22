"""Build data/processed/<site>.parquet (+ <site>_quality.json) for every site.

Usage (from the repo root):
    uv run python scripts/build_processed.py                     # all sites
    uv run python scripts/build_processed.py pvdaq_1423 tunis    # some sites
    uv run python scripts/build_processed.py --refresh pvdaq_1423  # rebuild interim too
"""

import json
import sys
import time

from solarops.config import load_sites
from solarops.ingestion.build import build_site


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    refresh = "--refresh" in sys.argv
    site_ids = args or list(load_sites())
    for site_id in site_ids:
        started = time.time()
        print(f"== {site_id}", flush=True)
        report = build_site(site_id, refresh_interim=refresh)
        print(json.dumps(report, indent=1), flush=True)
        print(f"   done in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
