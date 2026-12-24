"""Serve the Prefect flows on their schedules (configs/pipelines.yaml), Phase 8.

Needs a Prefect server for the schedules and the UI. Two terminals, from the repo root:

    uv run python -m prefect server start                       # UI: http://127.0.0.1:4200
    $env:PREFECT_API_URL = "http://127.0.0.1:4200/api"
    uv run python scripts/serve_flows.py

This process waits and runs each flow when its schedule comes (or when you press
"Run" in the UI). Stop it with Ctrl+C. Docker will run it as a container later.
"""

from prefect import serve

from solarops.pipelines import flows
from solarops.pipelines.replay import load_pipeline_config

if __name__ == "__main__":
    schedules = load_pipeline_config()["schedules"]
    tz = schedules["timezone"]
    serve(
        flows.daily_monitoring.to_deployment(
            name="daily", cron=schedules["daily_monitoring"], timezone=tz
        ),
        flows.training.to_deployment(name="monthly", cron=schedules["training"], timezone=tz),
        flows.replay_days.to_deployment(name="fast-forward"),  # manual only
        flows.start_replay.to_deployment(name="restart"),  # manual only
    )
