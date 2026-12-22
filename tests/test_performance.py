"""Tests for the performance model and LightGBM helpers, on synthetic data (no network)."""

import numpy as np
import pandas as pd
import pytest

from solarops.config import get_site
from solarops.features.build import FEATURE_COLUMNS
from solarops.models import lgbm, performance
from solarops.validation.schemas import FLAG_COLUMNS

SITE = get_site("tunis")


@pytest.fixture(autouse=True)
def small_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """Few boosting rounds: the tests check the plumbing, not the accuracy."""
    original = performance.load_model_config

    def config() -> dict:
        cfg = original()
        cfg["lightgbm"]["num_boost_round"] = 30
        cfg["performance"]["min_train_days"] = 200
        return cfg

    monkeypatch.setattr(performance, "load_model_config", config)
    monkeypatch.setattr(lgbm, "load_model_config", config)


def synthetic_site(years: int = 2) -> pd.DataFrame:
    """Processed-like table where power is a known function of irradiance."""
    rng = np.random.default_rng(0)
    index = pd.date_range("2022-01-01 01:00", periods=24 * 365 * years, freq="h", tz="UTC")
    index.name = "time"
    hour = (index - pd.Timedelta(minutes=30)).hour + 0.5
    season = 0.75 + 0.25 * np.cos(2 * np.pi * (index.day_of_year - 172) / 365)
    clouds = rng.uniform(0.3, 1.0, len(index))
    bell = np.clip(np.cos((hour - 11.5) / 12 * np.pi), 0, None) * season * clouds
    df = pd.DataFrame(
        {
            "ghi_wm2": 1000 * bell,
            "dni_wm2": 850 * bell,
            "dhi_wm2": 120 * bell,
            "gti_wm2": 1050 * bell,
            "temp_air_c": 20 + 10 * bell,
            "cloud_cover_pct": 100 * (1 - clouds),
            "wind_speed_ms": 3.0,
            "poa_wm2": 1050 * bell,
            "module_temp_c": 25 + 25 * bell,
        },
        index=index,
    )
    df["ac_power_w"] = SITE.capacity_kwp * 1000 * 0.8 * bell
    for flag in FLAG_COLUMNS:
        df[flag] = False
    df["flag_night"] = bell == 0
    df["is_valid"] = ~df["flag_night"]
    return df


def test_cross_validation_beats_clearsky_and_keeps_all_daytime_hours() -> None:
    df = synthetic_site()
    df.loc["2023-06-01":"2023-06-07", "is_valid"] = False  # a "fault" week
    predictions, report = performance.cross_validate(df, SITE, "weather")
    assert report["test_years"] == [2023]
    assert (predictions.index.year == 2023).all()
    assert not predictions["is_valid"].loc["2023-06-02"].any()  # kept, but marked
    assert report["skill_vs_clearsky"] > 0.5
    assert report["metrics"]["model"]["rmse_pct"] < 5


def test_sensor_feature_set_adds_site_sensors() -> None:
    df = synthetic_site(1)
    features = performance.performance_features(df, SITE, "weather_sensors")
    assert list(features.columns) == [*FEATURE_COLUMNS, "poa_wm2", "module_temp_c"]


def test_saved_model_gives_the_same_predictions(tmp_path) -> None:
    df = synthetic_site(1)
    booster, info = performance.train_final(df, SITE, "weather")
    lgbm.save(booster, tmp_path, "tunis_performance", info)
    loaded, loaded_info = lgbm.load(tmp_path, "tunis_performance")
    x = performance.performance_features(df.iloc[:200], SITE, "weather")
    base = x["physics_kw_per_kwp"] * info["physics_scale"]
    pd.testing.assert_series_equal(lgbm.predict(booster, x, base), lgbm.predict(loaded, x, base))
    assert loaded_info["features"] == FEATURE_COLUMNS
    assert loaded_info["weather_source"] == "observed"
