"""MLflow tracking and registry (Phase 6), on a temporary SQLite store: no network."""

from pathlib import Path
from typing import Any

import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from solarops.models import lgbm, registry, tracking

PERF = "testsite_performance_weather_sensors"  # registered as solarops-performance-testsite


def scores(rmse: float) -> dict[str, Any]:
    return {"n": 100, "mae_pct": rmse / 2, "rmse_pct": rmse, "bias_pct": 0.1}


def perf_report(rmse: float, skill: float = 0.3) -> dict[str, Any]:
    return {
        "test_years": [2020, 2021],
        "metrics": {"model": scores(rmse), "physics": scores(8.0), "clearsky": scores(12.0)},
        "skill_vs_physics": skill,
        "skill_vs_clearsky": 0.5,
        "model_rmse_pct_by_year": {"2020": rmse + 1, "2021": rmse - 1},
    }


def forecast_report() -> dict[str, Any]:
    block = {
        "metrics": {"model": scores(9.0), "physics": scores(10.0), "persistence": scores(14.0)},
        "skill_vs_physics": 0.1,
        "skill_vs_persistence": 0.36,
    }
    return {"test_period": "2025", "all_horizons": block, "by_horizon": {"1": block, "24": block}}


def test_flatten_scores_reads_performance_and_forecast_reports() -> None:
    perf = tracking.flatten_scores(perf_report(5.0))
    assert perf["model_rmse_pct"] == 5.0
    assert perf["clearsky_mae_pct"] == 6.0
    assert perf["skill_vs_physics"] == 0.3
    assert perf["n_hours"] == 100
    fc = tracking.flatten_scores(forecast_report())
    assert fc["persistence_rmse_pct"] == 14.0
    assert fc["skill_vs_persistence"] == 0.36


def test_curves_are_per_year_or_per_horizon() -> None:
    assert ("model_rmse_pct_by_year", 2020, 6.0) in tracking.curves(perf_report(5.0))
    points = tracking.curves(forecast_report())
    assert ("model_rmse_pct_by_horizon", 24, 9.0) in points
    assert ("skill_vs_persistence_by_horizon", 1, 0.36) in points


def test_promotion_rule() -> None:
    good = {"model_rmse_pct": 5.0, "skill_vs_physics": 0.2}
    assert registry.should_promote(good, None)[0]
    assert registry.should_promote(good, {"model_rmse_pct": 6.0})[0]
    assert not registry.should_promote(good, {"model_rmse_pct": 5.0})[0]  # must beat, not tie
    assert not registry.should_promote(good, {"model_rmse_pct": 4.0})[0]
    worse_than_physics = {"model_rmse_pct": 1.0, "skill_vs_physics": -0.1}
    promote, reason = registry.should_promote(worse_than_physics, None)
    assert not promote and "physics" in reason


def test_registered_names_follow_the_config() -> None:
    names = registry.registered_names(
        [
            "dataprize_2107_forecast_nolag",
            "dataprize_2107_forecast",
            "pvdaq_4_performance_weather",
            "pvdaq_4_performance_weather_sensors",
        ]
    )
    assert names == {
        "dataprize_2107_forecast_nolag": "solarops-forecast",
        "pvdaq_4_performance_weather_sensors": "solarops-performance-pvdaq_4",
    }


def test_reports_by_model_keeps_only_the_trained_sites() -> None:
    all_metrics = {
        "performance": {
            "pvdaq_4": {"weather": perf_report(5.0), "weather_sensors": perf_report(3.0)}
        },
        "forecast": {},
    }
    reports = tracking.reports_by_model(all_metrics, ["pvdaq_4"])
    assert set(reports) == {"pvdaq_4_performance_weather", "pvdaq_4_performance_weather_sensors"}


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MlflowClient:
    """A fresh MLflow store and a tiny saved model; data dir moved into tmp_path."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setenv("SOLAROPS_DATA_DIR", str(tmp_path / "data"))
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    (processed / "testsite.parquet").write_bytes(b"fake data")
    tracking.setup(
        uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        experiment="test",
        artifact_dir=tmp_path / "artifacts",
    )
    yield MlflowClient()
    while mlflow.active_run():
        mlflow.end_run()


def save_tiny_model(folder: Path) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.random((200, 3)), columns=["ghi", "temp", "hour"])
    booster = lgb.train(
        {"objective": "regression", "verbose": -1, "num_leaves": 4},
        lgb.Dataset(x, label=x["ghi"] * 0.8),
        num_boost_round=5,
    )
    info = {
        "site": "testsite",
        "model": "performance",
        "feature_set": "weather_sensors",
        "capacity_kwp": 1.0,
        "train_period": ["2020-01-01 00:00:00+00:00", "2021-12-31 23:00:00+00:00"],
    }
    lgbm.save(booster, folder, PERF, info)
    pd.DataFrame({"pred": [0.5]}).to_parquet(folder / f"{PERF}_oof.parquet")
    return x


def session(folder: Path, rmse: float) -> dict[str, dict[str, Any]]:
    """One training session: parent run, a child run for the model, register, promote."""
    with mlflow.start_run(run_name="train"):
        logged = tracking.log_models({PERF: perf_report(rmse)}, folder)
        return registry.register_and_promote(logged)


def test_runs_are_logged_with_params_metrics_tags_and_artifacts(
    store: MlflowClient, tmp_path: Path
) -> None:
    folder = tmp_path / "models"
    save_tiny_model(folder)
    with mlflow.start_run(run_name="train") as parent:
        logged = tracking.log_models({PERF: perf_report(5.0)}, folder)
    run = store.get_run(logged[PERF]["run_id"])
    assert run.data.tags["mlflow.parentRunId"] == parent.info.run_id
    assert run.data.params["feature_set"] == "weather_sensors"
    assert run.data.params["lgbm.num_leaves"] == "15"  # from configs/models.yaml
    assert run.data.params["train_start"].startswith("2020-01-01")
    assert run.data.metrics["model_rmse_pct"] == 5.0
    assert run.data.tags["data_sha256"] == tracking.file_sha256(
        tmp_path / "data" / "processed" / "testsite.parquet"
    )
    by_year = store.get_metric_history(run.info.run_id, "model_rmse_pct_by_year")
    assert sorted(m.step for m in by_year) == [2020, 2021]
    artifacts = {a.path for a in store.list_artifacts(run.info.run_id)}
    assert {f"{PERF}.json", "predictions"} <= artifacts


def test_champion_moves_only_to_a_better_model(store: MlflowClient, tmp_path: Path) -> None:
    folder = tmp_path / "models"
    x = save_tiny_model(folder)
    name = "solarops-performance-testsite"

    first = session(folder, rmse=5.0)[name]
    assert first == {**first, "version": "1", "promoted": True}
    worse = session(folder, rmse=6.0)[name]
    assert not worse["promoted"]
    assert str(store.get_model_version_by_alias(name, "champion").version) == "1"
    assert "does not beat" in store.get_model_version(name, "2").tags["promotion"]
    better = session(folder, rmse=4.0)[name]
    assert better["promoted"]
    assert str(store.get_model_version_by_alias(name, "champion").version) == "3"

    served = mlflow.lightgbm.load_model(registry.champion_uri(name))
    original, _ = lgbm.load(folder, PERF)
    assert np.allclose(served.predict(x), original.predict(x))
