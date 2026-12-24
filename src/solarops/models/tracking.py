"""Log training runs to MLflow (Phase 6).

Training (models/train.py) knows nothing about MLflow. `train_and_track` runs it, then
reads what it wrote to models/ and logs it:

    parent run "train <date>"          one per training session
        tags: git commit, whether the working tree had uncommitted changes
        child run per model, e.g. "pvdaq_4_performance_weather_sensors"
            params    LightGBM settings, site, feature set, training period, ...
            metrics   RMSE/MAE/bias of the model and of every baseline, skill scores,
                      curves: RMSE per test year (performance) or per horizon (forecast)
            tags      sha256 of the processed data file the model was trained on
            artifacts the model (MLflow LightGBM format), its info JSON, test predictions
        promotions.json  which registered models got a new champion (models/registry.py)

The model files in models/ and metrics.json are still written, so the API is unchanged.
"""

import hashlib
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import mlflow
import mlflow.lightgbm
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema

from solarops.config import REPO_ROOT, data_path, load_model_config, models_dir
from solarops.models import lgbm

Scalar = str | int | float | bool | None
CURVE_METRICS = [
    "model_rmse_pct",
    "physics_rmse_pct",
    "persistence_rmse_pct",
    "skill_vs_persistence",
]


def tracking_uri() -> str:
    """MLFLOW_TRACKING_URI if set, otherwise the local SQLite file of configs/models.yaml."""
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if uri:
        return uri
    db = Path(load_model_config()["mlflow"]["tracking_db"])
    db = db if db.is_absolute() else REPO_ROOT / db
    return f"sqlite:///{db.as_posix()}"


def setup(
    uri: str | None = None, experiment: str | None = None, artifact_dir: Path | None = None
) -> str:
    """Point MLflow at the store and select the experiment (created if new). Returns its id.

    A new experiment on a local store keeps its artifacts in `artifact_dir` (default:
    configs/models.yaml). On a tracking server the server decides where they go.
    """
    cfg = load_model_config()["mlflow"]
    uri = uri or tracking_uri()
    mlflow.set_tracking_uri(uri)
    name = experiment or cfg["experiment"]
    existing = mlflow.get_experiment_by_name(name)
    if existing is not None:
        experiment_id = existing.experiment_id
    else:
        location = None
        if not uri.startswith(("http://", "https://", "databricks")):
            folder = artifact_dir or REPO_ROOT / cfg["artifact_dir"]
            location = folder.resolve().as_uri()
        experiment_id = mlflow.create_experiment(name, artifact_location=location)
    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id


def reports_by_model(all_metrics: dict[str, Any], site_ids: list[str] | None = None) -> dict:
    """Map each model file name trained by `train_all` to its evaluation report."""
    cfg = load_model_config()
    chosen = (lambda s: True) if site_ids is None else (lambda s: s in site_ids)
    out: dict[str, dict[str, Any]] = {}
    for site in filter(chosen, cfg["performance"]["sites"]):
        for feature_set in cfg["performance"]["feature_sets"]:
            out[f"{site}_performance_{feature_set}"] = all_metrics["performance"][site][feature_set]
    for site in filter(chosen, cfg["forecast"]["sites"]):
        out[f"{site}_forecast"] = all_metrics["forecast"][site]
        out[f"{site}_forecast_nolag"] = all_metrics["forecast"][f"{site}_nolag"]
    return out


def flatten_scores(report: dict[str, Any]) -> dict[str, float]:
    """One evaluation block -> flat metrics: model_rmse_pct, physics_mae_pct, skill_vs_..."""
    block = report.get("all_horizons", report)  # forecast reports nest the overall scores
    out: dict[str, float] = {}
    for who, scores in block["metrics"].items():
        for key in ("rmse_pct", "mae_pct", "bias_pct"):
            out[f"{who}_{key}"] = float(scores[key])
    out["n_hours"] = float(block["metrics"]["model"]["n"])
    out.update({k: float(v) for k, v in block.items() if k.startswith("skill_vs_")})
    return out


def curves(report: dict[str, Any]) -> list[tuple[str, int, float]]:
    """(metric, step, value) points: RMSE per test year, or scores per forecast horizon."""
    points = [
        ("model_rmse_pct_by_year", int(year), float(v))
        for year, v in report.get("model_rmse_pct_by_year", {}).items()
    ]
    for horizon, block in report.get("by_horizon", {}).items():
        for name, value in flatten_scores(block).items():
            if name in CURVE_METRICS:
                points.append((f"{name}_by_horizon", int(horizon), value))
    return points


def params_from(info: dict[str, Any]) -> dict[str, Scalar]:
    """What the model was trained with: LightGBM settings, its info JSON, its model config."""
    cfg = load_model_config()
    params: dict[str, Scalar] = {f"lgbm.{k}": v for k, v in cfg["lightgbm"]["params"].items()}
    params["lgbm.num_boost_round"] = cfg["lightgbm"]["num_boost_round"]
    params.update({k: v for k, v in info.items() if isinstance(v, Scalar)})
    if "train_period" in info:
        params["train_start"], params["train_end"] = (str(t) for t in info["train_period"])
    params["n_features"] = len(info.get("features", []))
    kind = info.get("model")
    if kind in ("performance", "forecast"):
        for key, value in cfg[kind].items():
            if isinstance(value, Scalar):
                params[f"{kind}.{key}"] = value
    return params


def signature(features: list[str]) -> ModelSignature:
    """Input schema of a model: its feature columns, all numbers."""
    return ModelSignature(inputs=Schema([ColSpec("double", name) for name in features]))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_tags() -> dict[str, str]:
    """Commit of the code that trained the models, and whether it had uncommitted edits."""

    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False
        )
        return result.stdout.strip() if result.returncode == 0 else ""

    commit = git("rev-parse", "HEAD")
    return {
        "git_commit": commit or "unknown",
        "git_dirty": str(bool(git("status", "--porcelain", "--untracked-files=no"))),
    }


def log_model_run(name: str, report: dict[str, Any], folder: Path) -> dict[str, str]:
    """One child run for the model saved as `folder/<name>.txt`. Returns run id and model URI."""
    booster, info = lgbm.load(folder, name)
    tags = {"model_kind": str(info.get("model")), "site": str(info.get("site"))}
    data_file = data_path("processed") / f"{info.get('site')}.parquet"
    if data_file.exists():
        tags["data_sha256"] = file_sha256(data_file)
    with mlflow.start_run(run_name=name, nested=True, tags=tags) as run:
        mlflow.log_params(params_from(info))
        mlflow.log_metrics(flatten_scores(report))
        for metric, step, value in curves(report):
            mlflow.log_metric(metric, value, step=step)
        model_info = mlflow.lightgbm.log_model(
            booster,
            name="model",
            signature=signature(booster.feature_name()),
            pip_requirements=[f"lightgbm=={lgb.__version__}"],  # skip slow inference
        )
        mlflow.log_artifact(str(folder / f"{name}.json"))
        for suffix in ("_oof.parquet", "_test.parquet"):
            if (folder / f"{name}{suffix}").exists():
                mlflow.log_artifact(str(folder / f"{name}{suffix}"), "predictions")
    return {"run_id": run.info.run_id, "model_uri": model_info.model_uri}


def log_models(reports: dict[str, dict[str, Any]], folder: Path) -> dict[str, dict[str, str]]:
    """A child run per model, inside the active parent run."""
    return {name: log_model_run(name, report, folder) for name, report in reports.items()}


def train_and_track(site_ids: list[str] | None = None) -> tuple[dict, dict]:
    """Train (models/train.py), log every model to MLflow, register and promote.

    Returns (all metrics, promotion results per registered model).
    """
    from solarops.models.registry import register_and_promote
    from solarops.models.train import train_all

    setup()
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    tags = {**git_tags(), "sites": ",".join(site_ids) if site_ids else "all"}
    with mlflow.start_run(run_name=f"train {stamp}", tags=tags):
        all_metrics = train_all(site_ids)
        logged = log_models(reports_by_model(all_metrics, site_ids), models_dir())
        promotions = register_and_promote(logged)
        mlflow.log_dict(promotions, "promotions.json")
    return all_metrics, promotions
