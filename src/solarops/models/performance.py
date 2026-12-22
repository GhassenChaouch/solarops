"""Performance model: OBSERVED weather -> the power the system SHOULD produce.

The model learns the CORRECTION to the calibrated pvlib physics model (see
configs/models.yaml): expected = physics * scale + LightGBM(features).

Used in Phase 4: actual power far below this expectation means a fault, shading or
soiling. So the model must describe a healthy system:
  - it trains only on valid hours (no outages, no flagged problems);
  - it never sees past power (it would copy a fault instead of revealing it).

Two feature sets:
  weather          Open-Meteo weather + physics features: works at any site
  weather_sensors  + the site's own POA irradiance and module temperature sensors

Evaluation: expanding yearly splits (train on all years before N, test on N, with a
gap). Out-of-fold predictions are kept for every daytime hour, valid or not: Phase 4
can use them directly.
"""

from typing import Any, Literal

import pandas as pd

from solarops.config import Site, load_model_config
from solarops.features.build import SENSOR_COLUMNS, build_features, target_kw_per_kwp
from solarops.models import lgbm
from solarops.models.baseline import clearsky_kw_per_kwp, fit_scale, physics_baseline
from solarops.models.evaluate import metrics, skill_score, yearly_splits

FeatureSet = Literal["weather", "weather_sensors"]


def performance_features(df: pd.DataFrame, site: Site, feature_set: FeatureSet) -> pd.DataFrame:
    """Model inputs for the performance model."""
    features = build_features(df, site, "observed")
    if feature_set == "weather_sensors":
        features = features.join(df[SENSOR_COLUMNS])
    return features


def cross_validate(
    df: pd.DataFrame, site: Site, feature_set: FeatureSet
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Yearly out-of-fold predictions and metrics for one site.

    Returns (predictions, report). predictions has, for every daytime hour of each test
    year: actual, model, physics, clearsky, is_valid, test_year.
    """
    cfg = load_model_config()["performance"]
    features = performance_features(df, site, feature_set)
    target = target_kw_per_kwp(df, site)
    trainable = df["is_valid"] & target.notna()
    day = ~df["flag_night"]
    clearsky = clearsky_kw_per_kwp(df.index, site)

    folds = []
    for year, train_idx, test_idx in yearly_splits(
        df.index, cfg["gap_hours"], cfg["min_train_days"]
    ):
        train_rows = train_idx[trainable.loc[train_idx].to_numpy()]
        test_rows = test_idx[day.loc[test_idx].to_numpy()]
        if len(train_rows) == 0 or len(test_rows) == 0:
            continue
        physics_scale = fit_scale(
            features.loc[train_rows, "physics_kw_per_kwp"], target.loc[train_rows]
        )
        base = physics_baseline(features, physics_scale)
        booster = lgbm.train(features.loc[train_rows], target.loc[train_rows], base.loc[train_rows])
        clearsky_scale = fit_scale(clearsky.loc[train_rows], target.loc[train_rows])
        folds.append(
            pd.DataFrame(
                {
                    "actual": target.loc[test_rows],
                    "model": lgbm.predict(booster, features.loc[test_rows], base.loc[test_rows]),
                    "physics": base.loc[test_rows],
                    "clearsky": clearsky.loc[test_rows] * clearsky_scale,
                    "is_valid": df.loc[test_rows, "is_valid"],
                    "test_year": year,
                }
            )
        )
    predictions = pd.concat(folds)
    return predictions, report_from(predictions)


def report_from(predictions: pd.DataFrame) -> dict[str, Any]:
    """Metrics on valid hours: pooled over all test years, and per year for the model."""
    valid = predictions[predictions["is_valid"]]
    pooled = {
        name: metrics(valid["actual"], valid[name]) for name in ["model", "physics", "clearsky"]
    }
    return {
        "test_years": sorted(int(y) for y in valid["test_year"].unique()),
        "metrics": pooled,
        "skill_vs_physics": skill_score(pooled["model"]["rmse_pct"], pooled["physics"]["rmse_pct"]),
        "skill_vs_clearsky": skill_score(
            pooled["model"]["rmse_pct"], pooled["clearsky"]["rmse_pct"]
        ),
        "model_rmse_pct_by_year": {
            int(year): metrics(g["actual"], g["model"])["rmse_pct"]
            for year, g in valid.groupby("test_year")
        },
    }


def train_final(df: pd.DataFrame, site: Site, feature_set: FeatureSet) -> tuple[Any, dict]:
    """Train on all valid hours (for use in Phase 4/5). Returns (booster, info)."""
    features = performance_features(df, site, feature_set)
    target = target_kw_per_kwp(df, site)
    rows = df["is_valid"] & target.notna()
    physics_scale = fit_scale(features.loc[rows, "physics_kw_per_kwp"], target[rows])
    base = physics_baseline(features, physics_scale)
    booster = lgbm.train(features[rows], target[rows], base[rows])
    info = {
        "site": site.id,
        "model": "performance",
        "feature_set": feature_set,
        "weather_source": "observed",
        "target": "ac_power_w / (capacity_kwp * 1000)",
        "capacity_kwp": site.capacity_kwp,
        "train_period": [str(df.index[rows][0]), str(df.index[rows][-1])],
        "train_rows": int(rows.sum()),
        "physics_scale": physics_scale,
        "predicts": "physics_kw_per_kwp * physics_scale + model output",
    }
    return booster, info
