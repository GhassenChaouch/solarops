"""The work behind the API routes, as plain functions (no FastAPI here).

Errors are plain Python exceptions; main.py turns them into HTTP codes:
  LookupError      -> 404 (unknown site, no model, no data in the range)
  ValueError       -> 422 (bad parameters)
  openmeteo.WeatherUnavailable (a ConnectionError) -> 503
"""

from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd

from solarops import quote
from solarops.api.store import Store
from solarops.config import Site, load_model_config, load_sites
from solarops.features.build import build_features
from solarops.ingestion import openmeteo
from solarops.ingestion.simulate import simulate_power
from solarops.models import lgbm
from solarops.models.baseline import clearsky_kw_per_kwp, physics_baseline
from solarops.models.performance import FeatureSet, performance_features
from solarops.monitoring import cleaning
from solarops.monitoring.signals import daily_signal, load_monitoring_config, local_dates
from solarops.pipelines.replay import ReplayState, read_alerts

MAX_EXPECTED_DAYS = 31


def zero_at_night(per_kwp: pd.Series, features: pd.DataFrame) -> pd.Series:
    """No power without sunlight: the model's correction can leave small non-zero values
    at night (physics is 0 there), so force 0 when the clear-sky GHI is 0."""
    return per_kwp.where(features["clearsky_ghi_wm2"] > 0, 0.0)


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
    expected = zero_at_night(lgbm.predict(booster, features, base).fillna(0.0), features)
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
    capacity = {i: s.capacity_kwp for i, s in load_sites().items()}
    tariff = load_monitoring_config()["cleaning"]["tariff_tnd_per_kwh"]

    def lost(row: Any) -> tuple[float | None, float | None]:
        """Whole-system kWh lost and its STEG value (None for an unknown site)."""
        if row.site not in capacity:
            return None, None
        kwh = float(row.lost_kwh_per_kwp) * capacity[row.site]
        return round(kwh, 1), round(kwh * tariff, 1)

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
            "lost_kwh": lost(row)[0],
            "lost_tnd": lost(row)[1],
        }
        for row in table.itertuples()
    ]


# --- any location ---------------------------------------------------------------------


def custom_site(
    latitude: float, longitude: float, capacity_kwp: float, tilt_deg: float, azimuth_deg: float
) -> Site:
    """A Site for a location that isn't in the registry.

    Its time zone (used only to group hours into local days) is the solar one from the
    longitude, e.g. Tunis (10.2 E) -> UTC+1. Good enough for daily totals; DST is ignored.
    """
    offset = round(longitude / 15)
    return Site(
        id="custom",
        name=f"{latitude:.3f}, {longitude:.3f}",
        kind="simulated",
        latitude=latitude,
        longitude=longitude,
        timezone=f"Etc/GMT{-offset:+d}",  # the sign of Etc/ names is reversed
        capacity_kwp=capacity_kwp,
        tilt_deg=tilt_deg,
        azimuth_deg=azimuth_deg,
    )


def now_hour() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(UTC)).floor("h")


def site_today(site: Site) -> date:
    """Today's date at the site (local)."""
    return pd.Timestamp.now(tz=site.timezone).date()


# --- forecast -------------------------------------------------------------------------


def forecast(store: Store, site: Site, issued: pd.Timestamp | None = None) -> dict[str, Any]:
    """Power for the next 48 h from the latest Open-Meteo forecast run.

    The weather goes through the training feature pipeline (build_features); each hour's
    lead time is the horizon_h feature. The model is the no-lag variant (no past power
    needed), so this works anywhere; without the model file, the calibrated physics.
    """
    cfg = load_model_config()["serving"]
    issued = issued if issued is not None else now_hour()
    weather = openmeteo.fetch_live(site, past_days=1, forecast_days=3)
    hours = cfg["forecast_hours"]
    weather = weather[
        (weather.index > issued) & (weather.index <= issued + pd.Timedelta(hours=hours))
    ]
    if weather.empty:
        raise openmeteo.WeatherUnavailable("the forecast has no hours after the issue time")

    features = build_features(weather, site, "observed")
    features["horizon_h"] = ((features.index - issued) / pd.Timedelta(hours=1)).astype(float)
    method, scale = "physics", 1.0
    if store.has_model(cfg["forecast_model"]):
        booster, info = store.model(cfg["forecast_model"])
        scale = info["physics_scale"]
        base = physics_baseline(features, scale)
        per_kwp = lgbm.predict(booster, features, base).fillna(0.0)
        method = "model"
    else:
        base = physics_baseline(features, scale)
        per_kwp = base.clip(lower=0)
    per_kwp = zero_at_night(per_kwp, features)

    kw = per_kwp * site.capacity_kwp
    hourly = pd.DataFrame(
        {
            "time": features.index,
            "horizon_h": features["horizon_h"].astype(int),
            "kw": kw.round(3),
            "physics_kw": (base.clip(lower=0) * site.capacity_kwp).round(3),
            "ghi_wm2": weather["ghi_wm2"].round(1),
            "cloud_cover_pct": weather["cloud_cover_pct"].round(0),
            "temp_air_c": weather["temp_air_c"].round(1),
            "precip_mm": weather["precip_mm"].round(1),
        }
    )
    days = local_dates(kw.index, site)
    daylight = (features["clearsky_ghi_wm2"] > 0).groupby(days).any()
    daily = kw.groupby(days).sum().round(2)[daylight]  # skip the rest of tonight
    return {
        "site_id": site.id,
        "issued_at": issued.to_pydatetime(),
        "method": method,
        "model": cfg["forecast_model"] if method == "model" else None,
        "capacity_kwp": site.capacity_kwp,
        "timezone": site.timezone,
        "hourly": hourly.to_dict(orient="records"),
        "daily": [{"date": d, "kwh": float(v)} for d, v in daily.items()],
    }


# --- cleaning -------------------------------------------------------------------------


def cleaning_advice(
    store: Store, site: Site, last_cleaned: date | None = None, today: date | None = None
) -> dict[str, Any]:
    """Today's cleaning advice from live weather.

    Open-Meteo gives the last 92 days (rain -> soiling since the last washing rain) and the
    next 8 days (rain forecast). Daily energy is simulated with pvlib from the same weather,
    so this works for any location. Soiling rate and prices: configs/monitoring.yaml.
    """
    s = cleaning.settings_for(site)
    weather = openmeteo.fetch_live(site, past_days=92, forecast_days=8)
    power = simulate_power(weather.fillna({"wind_speed_ms": 1.0}), site)["ac_power_w"]
    days = local_dates(weather.index, site)
    energy = (power.groupby(days).sum() / 1000).rename("kwh")
    rain = weather["precip_mm"].groupby(days).sum()
    energy.index = rain.index = pd.DatetimeIndex(rain.index)

    today_ts = pd.Timestamp(today or site_today(site))
    if today_ts not in rain.index:
        raise openmeteo.WeatherUnavailable(f"no weather for {today_ts.date()} in the forecast")
    past_energy = energy[energy.index < today_ts].iloc[-14:]
    recent = float(past_energy.mean())
    loss = cleaning.current_loss(
        rain[rain.index <= today_ts], s, pd.Timestamp(last_cleaned) if last_cleaned else None
    )
    ahead = rain[rain.index >= today_ts].iloc[: s.forecast_days]
    advice = cleaning.recommend(loss, recent, ahead, s, today_ts)
    wet = rain[(rain.index <= today_ts) & (rain >= s.rain_reset_mm)]

    backtest = None
    try:
        table = store.monitoring_csv("cleaning_backtest.csv")
        rows = table[table["site"] == site.id]
        if len(rows):
            backtest = rows.drop(columns="site").to_dict(orient="records")
    except FileNotFoundError:
        pass
    return {
        "site_id": site.id,
        **advice,
        "recent_daily_kwh": round(recent, 2),
        "last_washing_rain": wet.index[-1].date() if len(wet) else None,
        "rain_next_days": [{"date": d.date(), "mm": round(float(v), 1)} for d, v in ahead.items()],
        "soiling_rate_pct_per_day": round(100 * s.rate, 3),
        "tariff_tnd_per_kwh": s.tariff_tnd_per_kwh,
        "backtest": backtest,
    }


# --- sales quote ----------------------------------------------------------------------


def estimate(
    site: Site,
    consumption_kwh: list[float],
    price_tnd: float | None = None,
    subsidy_tnd: float | None = None,
) -> dict[str, Any]:
    """Yield and savings quote (solarops.quote) for a site or any location."""
    try:
        result = quote.quote(site, consumption_kwh, price_tnd, subsidy_tnd)
    except (openmeteo.requests.RequestException, RuntimeError) as err:
        raise openmeteo.WeatherUnavailable(f"Open-Meteo archive unavailable: {err}") from err
    return {"site_id": site.id, **result}


# --- live monitoring (replay simulator, Phase 8) ----------------------------------------

REPORT_GRACE_DAYS = 7  # an alert up to a week after an injected fault still caught it


def live_status(store: Store) -> dict[str, Any]:
    """The replay's clock, each site's day, the alert log and how the test faults went."""
    paths = store.replay_paths()
    state = ReplayState.load(paths.state)
    log = read_alerts(paths)
    tariff = load_monitoring_config()["cleaning"]["tariff_tnd_per_kwh"]
    sites = []
    for site_id, window in state.sites.items():
        start, end = date.fromisoformat(window["start"]), date.fromisoformat(window["end"])
        total = (end - start).days + 1
        today = state.today(site_id)
        sites.append(
            {
                "site_id": site_id,
                "today": today or (end if state.day > total else start),
                "day": min(max(state.day, 0), total),
                "days_total": total,
                "finished": state.day > total,
                "replay_start": start,
                "replay_end": end,
            }
        )
    # each site replays its own year: order by replay day, not by calendar date
    starts = log["site"].map({s: pd.Timestamp(w["start"]) for s, w in state.sites.items()})
    log = log.assign(replay_day=(log["first_seen"] - starts).dt.days + 1)
    log = log[log["replay_day"] >= 1].sort_values(["replay_day", "start"], ascending=False)
    alerts = [
        {
            "site_id": row.site,
            "kind": row.kind,
            "start": row.start.date(),
            "detected": row.detected.date(),
            "first_seen": row.first_seen.date(),
            "replay_day": int(row.replay_day),
            "end": None if pd.isna(row.end) else row.end.date(),
            "open": bool(pd.isna(row.end)),
            "days_to_report": (row.first_seen - row.start).days,
            "mean_ratio": round(float(row.mean_ratio), 3),
            "lost_kwh": round(float(row.lost_kwh), 1),
            "lost_tnd": round(float(row.lost_kwh) * tariff, 1),
        }
        for row in log.itertuples()
    ]
    return {
        "day": state.day,
        "sites": sites,
        "alerts": alerts,
        "test_faults": [
            injected_outcome(site_id, f, log, state) for site_id, f in state.faults.items()
        ],
    }


def injected_outcome(
    site_id: str, fault: dict[str, Any], log: pd.DataFrame, state: ReplayState
) -> dict[str, Any]:
    """Was this synthetic fault reported, how fast, and as what?"""
    start, end = pd.Timestamp(fault["start"]), pd.Timestamp(fault["end"])
    current = state.today(site_id) or date.fromisoformat(state.sites[site_id]["end"])
    reached = state.day > 0 and pd.Timestamp(current) >= start
    losses = log[
        (log["site"] == site_id)
        & (log["kind"] != "over_performance")
        & (log["first_seen"] >= start)
        & (log["first_seen"] < end + pd.Timedelta(days=REPORT_GRACE_DAYS))
    ].sort_values("first_seen")
    caught = not losses.empty
    first = losses.iloc[0] if caught else None
    return {
        "site_id": site_id,
        "kind": fault["kind"],
        "start": start.date(),
        "end": end.date(),
        "reached": bool(reached),
        "caught": caught,
        "days_to_report": int((first["first_seen"] - start).days) if caught else None,
        "reported_as": first["kind"] if caught else None,
    }


def live_daily(store: Store, site: Site, days: int) -> list[dict[str, Any]]:
    """Produced vs expected energy per local day, for the last `days` replay days."""
    paths = store.replay_paths()
    path = paths.expected(site.id)
    if not path.exists():
        raise LookupError(f"'{site.id}' is not part of the replay")
    daily = daily_signal(pd.read_parquet(path), site).dropna(subset=["ratio"])
    state = ReplayState.load(paths.state)
    today = state.today(site.id) or date.fromisoformat(state.sites[site.id]["end"])
    daily = daily.loc[: pd.Timestamp(today)].tail(days)
    return [
        {
            "date": day.date(),
            "actual_kwh": round(float(row.actual) * site.capacity_kwp, 2),
            "expected_kwh": round(float(row.expected) * site.capacity_kwp, 2),
            "ratio": round(float(row.ratio), 3),
        }
        for day, row in daily.iterrows()
    ]
