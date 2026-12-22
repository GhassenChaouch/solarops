"""Train and evaluate every model, then write files to models/ (configs/models.yaml).

Outputs, per site:
    <site>_performance_<feature_set>.txt / .json     final model (all valid hours)
    <site>_performance_<feature_set>_oof.parquet      out-of-fold predictions (yearly CV)
    <site>_forecast.txt / .json                       forecast model (trained before test year)
    <site>_forecast_test.parquet                      test-year predictions, every horizon
and metrics.json with every score.

Plain functions without orchestration: a Prefect flow or an MLflow run can wrap them.
"""

import json
from typing import Any

import pandas as pd

from solarops.config import data_path, get_site, load_model_config, models_dir
from solarops.models import forecast, lgbm, performance


def load_processed(site_id: str) -> pd.DataFrame:
    return pd.read_parquet(data_path("processed") / f"{site_id}.parquet")


def train_performance(site_id: str) -> dict[str, Any]:
    """Cross-validate and train the performance model(s) of one site."""
    site = get_site(site_id)
    df = load_processed(site_id)
    out = models_dir()
    results = {}
    for feature_set in load_model_config()["performance"]["feature_sets"]:
        name = f"{site_id}_performance_{feature_set}"
        predictions, report = performance.cross_validate(df, site, feature_set)
        predictions.to_parquet(out / f"{name}_oof.parquet")
        booster, info = performance.train_final(df, site, feature_set)
        lgbm.save(booster, out, name, {**info, "cv": report})
        results[feature_set] = report
    return results


def train_forecast(site_id: str, use_lags: bool = True) -> dict[str, Any]:
    """Evaluate and save the forecast model of one site (name ends in _nolag without lags)."""
    site = get_site(site_id)
    df = load_processed(site_id)
    predictions, report, booster, info = forecast.evaluate_site(df, site, use_lags)
    out = models_dir()
    name = f"{site_id}_forecast" + ("" if use_lags else "_nolag")
    predictions.to_parquet(out / f"{name}_test.parquet")
    lgbm.save(booster, out, name, {**info, "test": report["all_horizons"]})
    return report


def train_all(site_ids: list[str] | None = None) -> dict[str, Any]:
    """Every configured model (or only those of `site_ids`); writes models/metrics.json."""
    cfg = load_model_config()
    out = models_dir()
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.json"
    all_metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    all_metrics.setdefault("performance", {})
    all_metrics.setdefault("forecast", {})
    for site_id in cfg["performance"]["sites"]:
        if site_ids is None or site_id in site_ids:
            print(f"performance: {site_id}", flush=True)
            all_metrics["performance"][site_id] = train_performance(site_id)
    for site_id in cfg["forecast"]["sites"]:
        if site_ids is None or site_id in site_ids:
            print(f"forecast: {site_id}", flush=True)
            all_metrics["forecast"][site_id] = train_forecast(site_id)
            all_metrics["forecast"][f"{site_id}_nolag"] = train_forecast(site_id, use_lags=False)
    metrics_path.write_text(json.dumps(all_metrics, indent=2))
    return all_metrics
