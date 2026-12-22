"""Tests for the forecast model (no network)."""

import numpy as np
import pandas as pd
import pytest

from solarops.config import get_site
from solarops.features.build import WEATHER_COLUMNS
from solarops.models import forecast, lgbm
from synthetic import synthetic_site

SITE = get_site("tunis")


@pytest.fixture(autouse=True)
def small_config(monkeypatch: pytest.MonkeyPatch) -> None:
    original = forecast.load_model_config

    def config() -> dict:
        cfg = original()
        cfg["lightgbm"]["num_boost_round"] = 30
        cfg["forecast"]["test_start"] = "2023-10-01"
        cfg["forecast"]["horizons_h"] = [1, 24, 48]
        return cfg

    monkeypatch.setattr(forecast, "load_model_config", config)
    monkeypatch.setattr(lgbm, "load_model_config", config)


def with_forecasts(df: pd.DataFrame, noise: float, d_start: str) -> pd.DataFrame:
    """Add hfc_/_d1/_d2 columns: observed weather + noise; day-ahead only from d_start."""
    rng = np.random.default_rng(1)
    out = df.copy()
    for column in WEATHER_COLUMNS:
        out[f"hfc_{column}"] = df[column] * (1 + noise * rng.normal(size=len(df)))
        for day in ["d1", "d2"]:
            values = df[column] * (1 + 2 * noise * rng.normal(size=len(df)))
            out[f"{column}_{day}"] = values.where(df.index >= pd.Timestamp(d_start, tz="UTC"))
    return out


def test_source_for_each_horizon() -> None:
    assert forecast.source_for(1) == "hfc"
    assert forecast.source_for(6) == "hfc"
    assert forecast.source_for(7) == "d1"
    assert forecast.source_for(24) == "d1"
    assert forecast.source_for(25) == "d2"
    assert forecast.source_for(48) == "d2"
    with pytest.raises(ValueError):
        forecast.source_for(49)


def test_features_never_read_observed_weather() -> None:
    df = with_forecasts(synthetic_site(1), noise=0.1, d_start="2022-01-01")
    features = forecast.horizon_features(df, SITE, 24, fallback_to_hfc=False)
    poisoned = df.assign(**{c: -999.0 for c in WEATHER_COLUMNS})
    again = forecast.horizon_features(poisoned, SITE, 24, fallback_to_hfc=False)
    pd.testing.assert_frame_equal(features, again)


def test_fallback_fills_missing_day_ahead_with_hfc_only_when_allowed() -> None:
    df = with_forecasts(synthetic_site(1), noise=0.1, d_start="2022-07-01")
    early = df.index[df.index < pd.Timestamp("2022-07-01", tz="UTC")]
    strict = forecast.horizon_features(df, SITE, 24, fallback_to_hfc=False)
    lenient = forecast.horizon_features(df, SITE, 24, fallback_to_hfc=True)
    assert strict.loc[early, "ghi_wm2"].isna().all()
    assert lenient.loc[early, "ghi_wm2"].notna().all()


def test_evaluate_site_reports_every_horizon_and_beats_clearsky() -> None:
    df = with_forecasts(synthetic_site(2), noise=0.05, d_start="2023-01-01")
    predictions, report, _, info = forecast.evaluate_site(df, SITE)
    assert predictions.index.min() >= pd.Timestamp("2023-10-01", tz="UTC")
    assert set(report["by_horizon"]) == {1, 24, 48}
    assert pd.Timestamp(info["train_period"][1]) < pd.Timestamp("2023-09-29", tz="UTC")
    assert report["all_horizons"]["skill_vs_clearsky"] > 0.3


def test_no_lag_variant_never_sees_past_power() -> None:
    df = with_forecasts(synthetic_site(2), noise=0.05, d_start="2023-01-01")
    predictions, report, booster, info = forecast.evaluate_site(df, SITE, use_lags=False)
    assert info["uses_power_lags"] is False
    assert not set(forecast.POWER_LAGS) & set(booster.feature_name())
    assert "horizon_h" in booster.feature_name()  # the weather source still depends on it
    assert predictions["persistence"].notna().any()  # the baseline still gets the lags
    assert report["all_horizons"]["skill_vs_clearsky"] > 0.3
