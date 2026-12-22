"""Forecast model: FORECAST weather -> power 1 to 48 hours ahead.

Leakage rules:
  - never observed weather: only forecasts, as they were known at issue time;
  - for horizon h, the weather comes from a forecast whose lead time is at least h
    (configs/models.yaml 'sources': hfc up to 6 h, the day-1 run up to 24 h, the day-2
    run up to 48 h). Using a fresher forecast than the horizon allows is cheating;
  - past power only up to the issue time t - h (features.add_power_lags);
  - train before the test year, with a gap.

One model serves all horizons: each training row is a (target hour, horizon) pair,
and `horizon_h` is a feature. Like the performance model, it learns a correction to the
calibrated physics model driven by the same forecast weather.

Day-1/day-2 forecasts exist only from 2024-03. Training before that uses the
historical forecasts (short leads) for every horizon: real forecasts, but better than
what a 24-48 h forecast would really have. The test year always uses the honest source.
The 'optimistic' score (test on historical forecasts) is reported too, to show the gap.

Two variants:
  with lags  (default)   past power is a feature: the best model for a monitored site
  no lags                weather + physics only: usable where there is no power history,
                         e.g. a forecast for any location (the API's /forecast)
"""

from typing import Any

import pandas as pd

from solarops.config import Site, load_model_config
from solarops.features.build import (
    Source,
    add_power_lags,
    build_features,
    target_kw_per_kwp,
    weather_from,
)
from solarops.models import lgbm
from solarops.models.baseline import (
    clearsky_kw_per_kwp,
    fit_scale,
    persistence_baseline,
    physics_baseline,
)
from solarops.models.evaluate import holdout_split, metrics, skill_score

METHODS = ["model", "physics", "persistence", "clearsky"]
POWER_LAGS = ["power_same_hour_lag", "power_mean_24h_lag"]


def model_columns(features: pd.DataFrame, use_lags: bool) -> list[str]:
    """The columns the model is trained on (the lag columns stay in the table: the
    persistence baseline needs them)."""
    return [c for c in features.columns if use_lags or c not in POWER_LAGS]


def source_for(horizon_h: int) -> Source:
    """The weather source allowed for a horizon (first one whose max covers it)."""
    for rule in load_model_config()["forecast"]["sources"]:
        if horizon_h <= rule["max_horizon_h"]:
            return rule["source"]
    raise ValueError(f"no weather source configured for a {horizon_h} h horizon")


def horizon_features(
    df: pd.DataFrame,
    site: Site,
    horizon_h: int,
    fallback_to_hfc: bool,
    source: Source | None = None,
) -> pd.DataFrame:
    """Features for one horizon: weather of its source (+ hfc where missing if allowed),
    physics, calendar, and power lags known at issue time."""
    source = source or source_for(horizon_h)
    weather = weather_from(df, source)
    if fallback_to_hfc and source != "hfc":
        weather = weather.combine_first(weather_from(df, "hfc"))
    # the renamed weather has the plain names, i.e. the 'observed' layout
    features = build_features(weather, site, "observed")
    return add_power_lags(features, target_kw_per_kwp(df, site), horizon_h)


def stacked(
    df: pd.DataFrame,
    site: Site,
    index: pd.DatetimeIndex,
    fallback_to_hfc: bool,
    source: Source | None = None,
) -> pd.DataFrame:
    """All horizons for the hours in `index`, one row per (hour, horizon)."""
    parts = []
    for h in load_model_config()["forecast"]["horizons_h"]:
        part = horizon_features(df, site, h, fallback_to_hfc, source).loc[index]
        parts.append(part)
    return pd.concat(parts)


def evaluate_site(
    df: pd.DataFrame, site: Site, use_lags: bool = True
) -> tuple[pd.DataFrame, dict[str, Any], Any, dict]:
    """Train before the test year, test on it. Returns (predictions, report, booster, info)."""
    cfg = load_model_config()["forecast"]
    target = target_kw_per_kwp(df, site)
    train_idx, test_idx = holdout_split(df.index, cfg["test_start"], cfg["gap_hours"])
    valid = df["is_valid"] & target.notna()
    train_idx = train_idx[valid.loc[train_idx].to_numpy()]
    test_idx = test_idx[valid.loc[test_idx].to_numpy()]

    x_train = stacked(df, site, train_idx, fallback_to_hfc=True)
    y_train = target.reindex(x_train.index)
    physics_scale = fit_scale(x_train["physics_kw_per_kwp"], y_train)
    columns = model_columns(x_train, use_lags)
    booster = lgbm.train(x_train[columns], y_train, physics_baseline(x_train, physics_scale))

    clearsky = clearsky_kw_per_kwp(df.index, site)
    clearsky_scale = fit_scale(clearsky.reindex(train_idx), target.loc[train_idx])

    x_test = stacked(df, site, test_idx, fallback_to_hfc=False)
    x_optimistic = stacked(df, site, test_idx, fallback_to_hfc=False, source="hfc")
    base_test = physics_baseline(x_test, physics_scale)
    predictions = pd.DataFrame(
        {
            "horizon_h": x_test["horizon_h"].astype(int),
            "actual": target.reindex(x_test.index).to_numpy(),
            "model": lgbm.predict(booster, x_test, base_test).to_numpy(),
            "physics": base_test.to_numpy(),
            "persistence": persistence_baseline(x_test).to_numpy(),
            "clearsky": (clearsky.reindex(x_test.index) * clearsky_scale).to_numpy(),
            "model_optimistic": lgbm.predict(
                booster, x_optimistic, physics_baseline(x_optimistic, physics_scale)
            ).to_numpy(),
        },
        index=x_test.index,
    )
    info = {
        "site": site.id,
        "model": "forecast",
        "uses_power_lags": use_lags,
        "target": "ac_power_w / (capacity_kwp * 1000)",
        "capacity_kwp": site.capacity_kwp,
        "horizons_h": cfg["horizons_h"],
        "weather_sources": cfg["sources"],
        "train_period": [str(train_idx[0]), str(train_idx[-1])],
        "train_rows": len(x_train),
        "physics_scale": physics_scale,
        "predicts": "physics_kw_per_kwp * physics_scale + model output",
    }
    return predictions, report_from(predictions), booster, info


def report_from(predictions: pd.DataFrame) -> dict[str, Any]:
    """Metrics on the rows where every method has a prediction, pooled and per horizon."""
    rows = predictions.dropna(subset=["actual", *METHODS, "model_optimistic"])

    def block(part: pd.DataFrame) -> dict[str, Any]:
        m = {name: metrics(part["actual"], part[name]) for name in [*METHODS, "model_optimistic"]}
        return {
            "metrics": m,
            "skill_vs_physics": skill_score(m["model"]["rmse_pct"], m["physics"]["rmse_pct"]),
            "skill_vs_persistence": skill_score(
                m["model"]["rmse_pct"], m["persistence"]["rmse_pct"]
            ),
            "skill_vs_clearsky": skill_score(m["model"]["rmse_pct"], m["clearsky"]["rmse_pct"]),
        }

    return {
        "test_period": [str(rows.index.min()), str(rows.index.max())],
        "all_horizons": block(rows),
        "by_horizon": {int(h): block(part) for h, part in rows.groupby("horizon_h")},
    }
