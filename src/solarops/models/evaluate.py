"""Evaluation helpers: time-based splits, error metrics and skill scores.

Splits are always by time, never random: neighbouring hours are almost identical, so a
random split would put "the answer" of each test hour in the training set. A gap between
train and test removes the last bit of overlap (lags, rolling means, slow weather).

Errors are on power per kWp, so x100 gives "% of installed capacity", which compares
sites of any size.
"""

from collections.abc import Iterator

import numpy as np
import pandas as pd


def metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """MAE, RMSE and bias as % of capacity, on the hours where both exist."""
    both = pd.concat([y_true, y_pred], axis=1).dropna()
    if both.empty:
        return {"n": 0, "mae_pct": np.nan, "rmse_pct": np.nan, "bias_pct": np.nan}
    error = both.iloc[:, 1] - both.iloc[:, 0]
    return {
        "n": len(both),
        "mae_pct": round(float(error.abs().mean() * 100), 3),
        "rmse_pct": round(float(np.sqrt((error**2).mean()) * 100), 3),
        "bias_pct": round(float(error.mean() * 100), 3),
    }


def skill_score(rmse_model: float, rmse_baseline: float) -> float:
    """1 - RMSE_model / RMSE_baseline: 0 = as good as the baseline, 1 = perfect, < 0 = worse."""
    if not rmse_baseline or np.isnan(rmse_baseline):
        return float("nan")
    return round(1 - rmse_model / rmse_baseline, 4)


def yearly_splits(
    index: pd.DatetimeIndex, gap_hours: int, min_train_days: int = 300
) -> Iterator[tuple[int, pd.DatetimeIndex, pd.DatetimeIndex]]:
    """Expanding-window splits: train on everything before year N (minus a gap), test on N.

    Years whose training history is shorter than `min_train_days` are skipped.
    """
    for year in sorted(set(index.year)):
        start = pd.Timestamp(year=year, month=1, day=1, tz="UTC")
        end = pd.Timestamp(year=year + 1, month=1, day=1, tz="UTC")
        train = index[index < start - pd.Timedelta(hours=gap_hours)]
        test = index[(index >= start) & (index < end)]
        if len(test) == 0 or len(train) == 0:
            continue
        if (train[-1] - train[0]) < pd.Timedelta(days=min_train_days):
            continue
        yield year, train, test


def holdout_split(
    index: pd.DatetimeIndex, test_start: str, gap_hours: int
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Train before `test_start` minus a gap; test from `test_start` on."""
    start = pd.Timestamp(test_start, tz="UTC")
    train = index[index < start - pd.Timedelta(hours=gap_hours)]
    test = index[index >= start]
    return train, test
