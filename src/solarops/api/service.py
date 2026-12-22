"""The work behind the API routes, as plain functions (no FastAPI here).

Errors are plain Python exceptions; main.py turns them into HTTP codes:
  LookupError      -> 404 (unknown site, no model, no data in the range)
  ValueError       -> 422 (bad parameters)
  WeatherUnavailable (ConnectionError) -> 503
"""

from datetime import date, timedelta
from typing import Any

import pandas as pd

from solarops.api.store import Store
from solarops.config import Site
from solarops.models import lgbm
from solarops.models.baseline import clearsky_kw_per_kwp, physics_baseline
from solarops.models.performance import FeatureSet, performance_features
from solarops.monitoring.signals import daily_signal, load_monitoring_config

MAX_EXPECTED_DAYS = 31


def performance_model_name(site: Site, feature_set: FeatureSet) -> str:
    return f"{site.id}_performance_{feature_set}"


def best_feature_set(store: Store, site: Site) -> FeatureSet:
    """With site sensors if that model exists (more accurate, Phase 3), else weather only."""
    if store.has_model(performance_model_name(site, "weather_sensors")):
        return "weather_sensors"
    return "weather"


def expected_power(
    store: Store,
    site: Site,
    start: date,
    end: date,
    feature_set: FeatureSet | None = None,
) -> dict[str, Any]:
    """Expected vs actual power, hour by hour and day by day, for start..end (UTC dates,
    end included).

    The stored observed weather goes through the SAME feature pipeline as training
    (models.performance.performance_features), then the saved model.
    """
    if site.kind == "simulated":
        raise LookupError(
            f"'{site.id}' has simulated production only: comparing it with an expectation "
            "says nothing. Use /forecast or /estimate for this site."
        )
    if end < start:
        raise ValueError("end must not be before start")
    if (end - start).days + 1 > MAX_EXPECTED_DAYS:
        raise ValueError(f"at most {MAX_EXPECTED_DAYS} days per request")
    feature_set = feature_set or best_feature_set(store, site)
    try:
        booster, info = store.model(performance_model_name(site, feature_set))
        df = store.processed_site(site.id)
    except FileNotFoundError as err:
        raise LookupError(str(err)) from err

    lo = pd.Timestamp(start, tz="UTC")
    hi = pd.Timestamp(end + timedelta(days=1), tz="UTC")
    df = df[(df.index > lo) & (df.index <= hi)]  # hour labels are bin ends
    if df.empty:
        raise LookupError(
            f"no data for '{site.id}' between {start} and {end} "
            f"(data: {site.data_start} to {site.data_end})"
        )

    features = performance_features(df, site, feature_set)
    base = physics_baseline(features, info["physics_scale"])
    expected = lgbm.predict(booster, features, base).fillna(0.0)
    actual = df["ac_power_w"] / (site.capacity_kwp * 1000)
    min_expected = load_monitoring_config()["signals"]["min_expected_kw_per_kwp"]
    usable = actual.notna() & (expected >= min_expected)

    hourly = pd.DataFrame(
        {
            "time": df.index,
            "actual_kw": (actual * site.capacity_kwp).round(3),
            "expected_kw": (expected * site.capacity_kwp).round(3),
            "physics_kw": (base * site.capacity_kwp).round(3),
            "ratio": (actual / expected).where(usable).round(3),
            "is_valid": df["is_valid"].astype(bool),
        }
    )
    pred = pd.DataFrame(
        {"actual": actual, "expected": expected, "clearsky": clearsky_kw_per_kwp(df.index, site)}
    )
    daily = daily_signal(pred, site)
    daily_rows = [
        {
            "date": day.date().isoformat(),
            "actual_kwh": round(row.actual * site.capacity_kwp, 2),
            "expected_kwh": round(row.expected * site.capacity_kwp, 2),
            "ratio": round(row.ratio, 3),
            "hours_used": int(row.hours),
        }
        for day, row in daily.dropna(subset=["ratio"]).iterrows()
    ]
    train_lo, train_hi = (pd.Timestamp(t) for t in info["train_period"])
    return {
        "site_id": site.id,
        "feature_set": feature_set,
        "in_sample": bool(df.index.min() <= train_hi and df.index.max() >= train_lo),
        "hourly": hourly.replace({float("nan"): None}).to_dict(orient="records"),
        "daily": daily_rows,
    }


def alerts(
    store: Store, site_id: str | None, kind: str | None, since: date | None
) -> list[dict[str, Any]]:
    """Phase 4 alerts, newest first, optionally filtered."""
    try:
        table = store.monitoring_csv("alerts.csv", parse_dates=["start", "detected", "end"])
    except FileNotFoundError as err:
        raise LookupError(str(err)) from err
    if site_id:
        table = table[table["site"] == site_id]
    if kind:
        table = table[table["kind"] == kind]
    if since:
        table = table[table["detected"] >= pd.Timestamp(since)]
    table = table.sort_values("detected", ascending=False)
    return [
        {
            "site_id": row.site,
            "kind": row.kind,
            "start": row.start.date(),
            "detected": row.detected.date(),
            "end": None if pd.isna(row.end) else row.end.date(),
            "open": bool(pd.isna(row.end)),
            "mean_ratio": round(float(row.mean_ratio), 3),
            "lost_kwh_per_kwp": round(float(row.lost_kwh_per_kwp), 2),
        }
        for row in table.itertuples()
    ]
