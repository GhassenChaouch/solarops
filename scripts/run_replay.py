"""Run the replay simulator from the command line (Prefect flows, Phase 8).

Usage (from the repo root, after dvc pull / dvc repro):
    uv run python scripts/run_replay.py start            # new replay, all replay sites
    uv run python scripts/run_replay.py start --inject   # ... with one synthetic fault per site
    uv run python scripts/run_replay.py days 30          # fast-forward 30 days
    uv run python scripts/run_replay.py day              # one day (what the schedule does)

Without PREFECT_API_URL the flows run on a temporary local Prefect server; with it
(see scripts/serve_flows.py) the runs show in the Prefect UI.
Results: data/live/ (alerts.csv, batches/, expected/, state.json).
"""

import sys

import pandas as pd

from solarops.pipelines import flows, replay


def main(args: list[str]) -> None:
    command = args[0] if args else "day"
    if command == "start":
        flows.start_replay(inject="--inject" in args, track="--no-track" not in args)
    elif command == "days":
        flows.replay_days(int(args[1]) if len(args) > 1 else 30)
    elif command == "day":
        flows.daily_monitoring()
    else:
        raise SystemExit(__doc__)
    alerts = replay.read_alerts(replay.ReplayPaths.from_config())
    if not alerts.empty:
        pd.set_option("display.width", 200)
        print("\nAlert log (data/live/alerts.csv)")
        print(alerts.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
