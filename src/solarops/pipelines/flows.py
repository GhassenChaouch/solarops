"""Prefect flows (Phase 8): when things run, with retries, logs and a run history.

    start_replay       train the replay models, score the known history, reset the clock
    daily_monitoring   one more replay day: ingest -> check -> expected power -> alerts
    replay             daily_monitoring N times in a row (fast-forward for a demo)
    training           dvc repro stage by stage, then dvc push; reports the MLflow champions

Prefect decides WHEN (schedules, retries, alerts on failure); DVC decides WHAT is out of
date (dvc.yaml); MLflow records what training produced. The work itself is in plain
functions (replay.py, the scripts), so each can also run without Prefect.

Schedules: scripts/serve_flows.py. UI: `uv run python -m prefect server start`.
"""

from typing import Any

import pandas as pd
from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact, create_table_artifact

from solarops.config import REPO_ROOT, load_model_config
from solarops.dashboard.labels import PROBLEMS
from solarops.monitoring.signals import load_monitoring_config
from solarops.pipelines import replay
from solarops.pipelines.replay import ReplayPaths, ReplayState


# --------------------------------------------------------------------------- replay
@task
def log_replay_models(state: ReplayState, paths: ReplayPaths) -> None:
    """Record the replay models in MLflow (experiment solarops-replay), like any model."""
    import lightgbm as lgb
    import mlflow
    import mlflow.lightgbm

    from solarops.models import lgbm, tracking

    tracking.setup(experiment="solarops-replay")
    with mlflow.start_run(run_name=f"replay models day {state.day}"):
        for site_id in state.sites:
            name = replay.model_name(site_id, state.feature_set)
            booster, info = lgbm.load(paths.models, name)
            with mlflow.start_run(run_name=name, nested=True, tags={"site": site_id}):
                mlflow.log_params(tracking.params_from(info))
                mlflow.log_params({f"replay_{k}": v for k, v in state.sites[site_id].items()})
                mlflow.lightgbm.log_model(
                    booster,
                    name="model",
                    signature=tracking.signature(booster.feature_name()),
                    pip_requirements=[f"lightgbm=={lgb.__version__}"],
                )


@flow(name="start-replay", log_prints=True)
def start_replay(
    sites: list[str] | None = None, inject: bool = False, track: bool = True
) -> dict[str, Any]:
    """Wipe data/live/, train a replay model per site, score its known history."""
    logger = get_run_logger()
    paths = ReplayPaths.from_config()
    state = replay.init_replay(paths, sites, inject)
    for site_id, window in state.sites.items():
        logger.info("%s replays %s -> %s", site_id, window["start"], window["end"])
    for site_id, fault in state.faults.items():
        logger.info("%s: synthetic %s planned from %s", site_id, fault["kind"], fault["start"])
    if track:
        log_replay_models(state, paths)
    return {"sites": state.sites, "faults": state.faults}


@task(retries=2, retry_delay_seconds=5)
def ingest(paths: ReplayPaths, state: ReplayState, site_id: str) -> pd.DataFrame | None:
    """Land and check today's batch. Retried: in real life this reads a remote upload."""
    return replay.ingest_batch(paths, state, site_id)


@task
def score(paths: ReplayPaths, state: ReplayState, site_id: str, batch: pd.DataFrame) -> int:
    return len(replay.score_batch(paths, state, site_id, batch))


@task
def detect(paths: ReplayPaths, state: ReplayState, site_id: str) -> pd.DataFrame:
    return replay.detect_alerts(paths, state, site_id)


def tnd_per_kwh() -> float:
    return float(load_monitoring_config()["cleaning"]["tariff_tnd_per_kwh"])


@flow(name="daily-monitoring", log_prints=True)
def daily_monitoring() -> dict[str, Any]:
    """One more replay day for every site. A site that fails does not stop the others."""
    logger = get_run_logger()
    paths = ReplayPaths.from_config()
    state = replay.advance_clock(paths)
    summary: dict[str, Any] = {"day": state.day, "sites": {}}
    new_alerts = []
    for site_id in state.sites:
        today = state.today(site_id)
        if today is None:
            summary["sites"][site_id] = "replay finished"
            continue
        try:
            batch = ingest(paths, state, site_id)
            hours = score(paths, state, site_id, batch)
            new = detect(paths, state, site_id)
        except Exception as error:
            logger.error("%s %s failed: %s", site_id, today, error)
            summary["sites"][site_id] = f"failed: {error}"
            continue
        summary["sites"][site_id] = f"{today}: {hours} hours, {len(new)} new alerts"
        new_alerts.append(new)
    alerts = pd.concat([a for a in new_alerts if not a.empty] or [pd.DataFrame()])
    summary["new_alerts"] = len(alerts)
    if not alerts.empty:
        report_alerts(alerts, state.day)
    logger.info("day %s: %s", state.day, summary["sites"])
    return summary


def report_alerts(alerts: pd.DataFrame, day: int) -> None:
    """New alerts as a table in the Prefect UI, in the words the dashboard uses."""
    logger = get_run_logger()
    rows = []
    for _, alert in alerts.iterrows():
        problem = PROBLEMS.get(alert["kind"])
        label = problem.label if problem else alert["kind"]
        rows.append(
            {
                "site": alert["site"],
                "problem": label,
                "since": str(pd.Timestamp(alert["start"]).date()),
                "energy lost so far (kWh)": round(float(alert["lost_kwh"]), 1),
                "value (TND)": round(float(alert["lost_kwh"]) * tnd_per_kwh(), 1),
                "what to do": problem.action if problem else "",
            }
        )
        logger.warning("NEW ALERT %s: %s since %s", alert["site"], label, rows[-1]["since"])
    create_table_artifact(rows, key="new-alerts", description=f"New alerts on replay day {day}")


@flow(name="replay", log_prints=True)
def replay_days(days: int = 30) -> dict[str, Any]:
    """Fast-forward: `days` daily monitoring runs in a row (each one a subflow)."""
    results = [daily_monitoring() for _ in range(days)]
    total = sum(r["new_alerts"] for r in results)
    log = replay.read_alerts(ReplayPaths.from_config())
    create_markdown_artifact(
        f"Replayed {days} days (now day {results[-1]['day']}). {total} new alerts, "
        f"{len(log)} in the log.",
        key="replay-summary",
    )
    return {"day": results[-1]["day"], "new_alerts": total}


# --------------------------------------------------------------------------- training
def pipeline_stages() -> list[str]:
    """dvc.yaml stages in run order: build@<site> for each site, then train, monitor."""
    import yaml

    spec = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))
    sites = spec["vars"][0]["sites"]
    return [f"build@{s}" for s in sites] + ["train", "monitor"]


@task(retries=1, retry_delay_seconds=30)
def repro(stage: str) -> bool:
    """`dvc repro <stage>` for this stage only. True if it ran, False if up to date."""
    from dvc.repo import Repo

    with Repo(str(REPO_ROOT)) as repo:
        ran = repo.reproduce(stage, single_item=True)
    get_run_logger().info("%s: %s", stage, "ran" if ran else "up to date")
    return bool(ran)


@task(retries=2, retry_delay_seconds=30)
def push() -> int:
    """`dvc push`: back up the data and models to the DVC remote."""
    from dvc.repo import Repo

    with Repo(str(REPO_ROOT)) as repo:
        return int(repo.push())


@task
def champions() -> list[dict[str, Any]]:
    """The version holding the champion alias of each registered model."""
    from mlflow import MlflowClient

    from solarops.models import tracking

    tracking.setup()
    client = MlflowClient()
    alias = load_model_config()["registry"]["alias"]
    rows = []
    for model in client.search_registered_models():
        champion = model.aliases.get(alias) if model.aliases else None
        rows.append({"model": model.name, "champion": champion, "latest": max_version(model)})
    return rows


def max_version(model: Any) -> str:
    versions = [int(v.version) for v in model.latest_versions or []]
    return str(max(versions)) if versions else "-"


@flow(name="training", log_prints=True)
def training(push_data: bool = True) -> dict[str, Any]:
    """Rebuild what is out of date (dvc.yaml), back it up, report the registry."""
    ran = {stage: repro(stage) for stage in pipeline_stages()}
    pushed = push() if push_data else 0
    registry = champions()
    create_table_artifact(registry, key="model-champions", description="MLflow champions")
    return {"ran": [s for s, r in ran.items() if r], "pushed_files": pushed}


# --- serving ---------------------------------------------------------------------------


def deployments(with_training: bool = True, track: bool = True) -> list[Any]:
    """The deployments scripts/serve_flows.py serves, with their schedules
    (configs/pipelines.yaml). `with_training=False` leaves out the monthly training (it needs
    the git checkout and the DVC remote); `track=False` makes replay restarts skip MLflow.
    """
    from prefect.schedules import Cron

    schedules = replay.load_pipeline_config()["schedules"]
    tz = schedules["timezone"]
    served = [
        daily_monitoring.to_deployment(
            name="daily", schedule=Cron(schedules["daily_monitoring"], timezone=tz)
        ),
        replay_days.to_deployment(name="fast-forward"),  # manual only
        start_replay.to_deployment(name="restart", parameters={"track": track}),  # manual
    ]
    if with_training:
        served.append(
            training.to_deployment(
                name="monthly", schedule=Cron(schedules["training"], timezone=tz)
            )
        )
    return served
