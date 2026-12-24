"""Serve the Prefect flows on their schedules (configs/pipelines.yaml), Phase 8.

Needs a Prefect server for the schedules and the UI. Two terminals, from the repo root:

    uv run python -m prefect server start                       # UI: http://127.0.0.1:4200
    $env:PREFECT_API_URL = "http://127.0.0.1:4200/api"
    uv run python scripts/serve_flows.py

This process waits and runs each flow when its schedule comes (or when you press
"Run" in the UI). Stop it with Ctrl+C.

In Docker (docker-compose.yml, profile "pipelines") the worker runs with
`--no-training --no-track`: the monthly training needs the git checkout and the DVC
remote, and the MLflow store lives on the host, so those stay on the host.
"""

import argparse

from prefect import serve

from solarops.pipelines.flows import deployments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--no-training", action="store_true", help="do not serve the monthly training flow"
    )
    parser.add_argument(
        "--no-track", action="store_true", help="replay restarts do not log to MLflow"
    )
    args = parser.parse_args()
    serve(*deployments(with_training=not args.no_training, track=not args.no_track))


if __name__ == "__main__":
    main()
