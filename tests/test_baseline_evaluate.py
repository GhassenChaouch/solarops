"""Tests for solarops.models.baseline and solarops.models.evaluate (no network)."""

import numpy as np
import pandas as pd

from solarops.config import get_site
from solarops.models.baseline import (
    clearsky_kw_per_kwp,
    fit_scale,
    persistence_baseline,
    physics_baseline,
)
from solarops.models.evaluate import holdout_split, metrics, skill_score, yearly_splits


def hours(start: str, n: int) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="h", tz="UTC", name="time")


def test_fit_scale_removes_bias() -> None:
    physics = pd.Series([0.0, 0.5, 1.0])
    target = pd.Series([0.0, 0.4, 0.8])
    scale = fit_scale(physics, target)
    assert np.isclose(scale, 0.8)
    features = pd.DataFrame({"physics_kw_per_kwp": physics})
    assert np.allclose(physics_baseline(features, scale), target)


def test_clearsky_power_is_zero_at_night_and_positive_at_noon() -> None:
    power = clearsky_kw_per_kwp(hours("2024-06-21 00:00", 24), get_site("tunis"))
    assert power.iloc[0] == 0  # midnight
    assert power.iloc[12] > 0.6  # around noon in June, clear sky


def test_persistence_reads_the_lag_column() -> None:
    lagged = pd.DataFrame({"power_same_hour_lag": [0.1, 0.2]})
    assert persistence_baseline(lagged).tolist() == [0.1, 0.2]


def test_metrics_in_percent_of_capacity() -> None:
    m = metrics(pd.Series([0.5, 0.5, np.nan]), pd.Series([0.6, 0.4, 0.9]))
    assert m["n"] == 2
    assert m["mae_pct"] == 10.0
    assert m["rmse_pct"] == 10.0
    assert m["bias_pct"] == 0.0


def test_skill_score() -> None:
    assert skill_score(5.0, 5.0) == 0.0
    assert skill_score(0.0, 5.0) == 1.0
    assert skill_score(10.0, 5.0) == -1.0
    assert np.isnan(skill_score(1.0, 0.0))


def test_yearly_splits_never_overlap_and_keep_the_gap() -> None:
    index = hours("2019-01-01", 24 * 365 * 4)
    splits = list(yearly_splits(index, gap_hours=24))
    assert [year for year, _, _ in splits] == [2020, 2021, 2022]
    for year, train, test in splits:
        assert train.max() < test.min() - pd.Timedelta(hours=23)
        assert (test.year == year).all()
        assert train.min() == index.min()  # expanding window


def test_holdout_split_gap() -> None:
    index = hours("2024-12-25", 24 * 14)
    train, test = holdout_split(index, "2025-01-01", gap_hours=48)
    assert test.min() == pd.Timestamp("2025-01-01", tz="UTC")
    assert train.max() < pd.Timestamp("2024-12-30", tz="UTC")
