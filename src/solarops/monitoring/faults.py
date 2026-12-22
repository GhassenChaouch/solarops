"""Fault detection on the daily performance ratio (measured / expected).

Detector, one pass over the days (what a daily monitoring job would do):
  1. Healthy level and noise of the site: median and MAD of the last 60 days' ratios
     (days inside an alert are left out, so a fault does not become "normal").
  2. Dead system: a day below 10% of expected opens an alert at once.
  3. Small persistent changes: two-sided CUSUM on the standardized ratio z.
       S_low  = max(0, S_low  - z - k)  grows while the system is below its level
       S_high = max(0, S_high + z - k)  grows while it is above (sensor or model issue)
     Each day adds its deviation beyond a slack k; noise cancels out, a real shift keeps
     adding up until S passes the alarm level h. The fault start is estimated as the
     day S last left zero. k is at least half the smallest shift worth an alert (5%):
     the classic CUSUM tuning, so 1-3% drifts of the expected-power model stay quiet.
     After a data gap of more than a week, CUSUM starts over.
  4. An alert closes after a few days back near the healthy level.

Cause, decided 7 days after the alert (what an operator would know by then):
  snow              any loss starting just after snowfall (panels covered, not broken)
  dead_inverter     the ratio is near 0
  shading           some hours of the day lost a lot, the others almost nothing
  soiling           the deficit grew gradually (small at the start, large at the end)
  partial_loss      a step down that stays (string, module or inverter problem)
  over_performance  above expected: a sensor or data problem rather than a real gain

Injection: synthetic faults added to healthy measured data, so the detector can be
scored with known answers (see evaluate.py in the same package).
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from solarops.config import Site
from solarops.monitoring.signals import (
    daily_signal,
    hourly_ratio_table,
    load_monitoring_config,
    local_dates,
    local_hours,
)

KINDS = ["dead_inverter", "partial_loss", "soiling", "shading"]


# --------------------------------------------------------------------------- injection
@dataclass(frozen=True)
class FaultEvent:
    """A synthetic fault: local dates [start, end), plus its size."""

    kind: str
    start: pd.Timestamp
    end: pd.Timestamp
    loss: float = 0.0  # partial_loss, shading: fraction of power lost
    rate_pct_per_day: float = 0.0  # soiling
    hours: tuple[int, ...] = field(default_factory=tuple)  # shading: local hours hit


def apply_fault(pred: pd.DataFrame, site: Site, event: FaultEvent) -> pd.DataFrame:
    """Copy of `pred` whose measured power carries the fault. Expected power is unchanged."""
    out = pred.copy()
    dates = pd.DatetimeIndex(local_dates(out.index, site))
    inside = (dates >= event.start) & (dates < event.end)
    if event.kind == "dead_inverter":
        factor = np.where(inside, 0.0, 1.0)
    elif event.kind == "partial_loss":
        factor = np.where(inside, 1 - event.loss, 1.0)
    elif event.kind == "soiling":
        days = (dates - event.start).days.to_numpy()
        loss = np.clip(event.rate_pct_per_day / 100 * (days + 1), 0, 0.9)
        factor = np.where(inside, 1 - loss, 1.0)
    elif event.kind == "shading":
        hit = inside & np.isin(local_hours(out.index, site), event.hours)
        factor = np.where(hit, 1 - event.loss, 1.0)
    else:
        raise ValueError(f"unknown fault kind {event.kind}")
    out["actual"] = out["actual"] * factor
    return out


def random_event(
    kind: str, start: pd.Timestamp, rng: np.random.Generator, day_hours: list[int]
) -> FaultEvent:
    """A fault of `kind` starting at `start`, sized from configs/monitoring.yaml ranges."""
    spec = load_monitoring_config()["injection"]["kinds"][kind]
    duration = int(rng.integers(spec["duration_days"][0], spec["duration_days"][1] + 1))
    end = start + pd.Timedelta(days=duration)
    if kind == "dead_inverter":
        return FaultEvent(kind, start, end)
    if kind == "partial_loss":
        return FaultEvent(kind, start, end, loss=float(rng.uniform(*spec["loss"])))
    if kind == "soiling":
        return FaultEvent(
            kind, start, end, rate_pct_per_day=float(rng.uniform(*spec["rate_pct_per_day"]))
        )
    # shading: consecutive hours at the start or the end of the productive day
    n = int(rng.integers(spec["n_hours"][0], spec["n_hours"][1] + 1))
    hours = day_hours[:n] if rng.random() < 0.5 else day_hours[-n:]
    return FaultEvent(kind, start, end, loss=float(rng.uniform(*spec["loss"])), hours=tuple(hours))


# --------------------------------------------------------------------------- detection
def _robust_level(history: list[float]) -> tuple[float, float]:
    """Healthy level and noise: median, and the standard deviation of the values left
    after cutting outliers (beyond 3.5 robust sigmas). On 30-60 days this is steadier
    than the MAD alone, which tends to underestimate the noise and cause false alarms."""
    values = np.asarray(history)
    median = float(np.median(values))
    mad_sigma = 1.4826 * float(np.median(np.abs(values - median)))
    kept = values[np.abs(values - median) <= 3.5 * max(mad_sigma, 1e-6)]
    sigma = float(kept.std(ddof=1)) if len(kept) > 2 else mad_sigma
    return median, max(sigma, 0.01)  # floor: a perfect series must not divide by ~0


def detect(pred: pd.DataFrame, site: Site, snowfall_cm: pd.Series | None = None) -> pd.DataFrame:
    """Alerts for one site. Columns: start, detected, end, kind, reference, mean_ratio,
    lost_kwh_per_kwp. Dates are local days; `end` is exclusive (the first healthy day),
    NaT while an alert is still open at the end of the data.

    `snowfall_cm`: optional daily snowfall per local day, to recognize snow cover.
    """
    cfg = load_monitoring_config()["faults"]
    daily = daily_signal(pred, site)
    if daily.empty:
        return _empty_alerts()
    hourly = hourly_ratio_table(pred, site)
    h = cfg["cusum_alarm_sigma"]

    history: list[float] = []
    s_low = s_high = 0.0
    low_start = high_start = None
    alert: dict | None = None
    recovered = 0
    alerts = []
    last_seen = None

    for day, ratio in daily["ratio"].items():
        if np.isnan(ratio):
            continue
        if last_seen is not None and (day - last_seen).days > cfg["max_gap_days"]:
            s_low = s_high = 0.0
            low_start = high_start = None
        last_seen = day
        if alert is not None:
            z = (ratio - alert["reference"]) / alert["sigma"]
            back = (
                z < cfg["recovery_sigma"] if alert["direction"] > 0 else z > -cfg["recovery_sigma"]
            )
            if alert["kind"] == "dead_inverter":
                back = back and ratio >= cfg["dead_ratio"]
            recovered = recovered + 1 if back else 0
            if recovered >= cfg["recovery_days"]:
                alert["end"] = day - pd.Timedelta(days=cfg["recovery_days"] - 1)
                alerts.append(alert)
                alert, recovered = None, 0
                s_low = s_high = 0.0
            continue

        if len(history) < cfg["min_reference_days"]:
            history.append(ratio)
            continue
        reference, sigma = _robust_level(history[-cfg["reference_days"] :])

        if ratio < cfg["dead_ratio"]:
            alert = _open(day, day, "dead_inverter", -1, reference, sigma)
            continue
        z = (ratio - reference) / sigma
        k = max(cfg["cusum_slack_sigma"], cfg["min_shift"] / 2 / sigma)
        s_low = max(0.0, s_low - z - k)
        s_high = max(0.0, s_high + z - k)
        low_start = day if s_low > 0 and low_start is None else (low_start if s_low > 0 else None)
        high_start = (
            day if s_high > 0 and high_start is None else (high_start if s_high > 0 else None)
        )
        if s_low > h:
            alert = _open(low_start, day, "drop", -1, reference, sigma)
        elif s_high > h:
            alert = _open(high_start, day, "over_performance", 1, reference, sigma)
        else:
            history.append(ratio)
        if alert is not None:
            s_low = s_high = 0.0
            low_start = high_start = None

    if alert is not None:
        alert["end"] = pd.NaT
        alerts.append(alert)
    return _finish(alerts, daily, hourly, snowfall_cm)


def _open(start, detected, kind, direction, reference, sigma) -> dict:
    return {
        "start": start,
        "detected": detected,
        "end": pd.NaT,
        "kind": kind,
        "direction": direction,
        "reference": reference,
        "sigma": sigma,
    }


def _empty_alerts() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["start", "detected", "end", "kind", "reference", "mean_ratio", "lost_kwh_per_kwp"]
    )


def _finish(
    alerts: list[dict], daily: pd.DataFrame, hourly: pd.DataFrame, snowfall_cm: pd.Series | None
) -> pd.DataFrame:
    """Classify each alert and add its size."""
    cfg = load_monitoring_config()["faults"]
    rows = []
    last_day = daily.index[-1]
    for a in alerts:
        end = a["end"] if not pd.isna(a["end"]) else last_day + pd.Timedelta(days=1)
        days = daily.loc[a["start"] : end - pd.Timedelta(days=1)]
        kind = a["kind"]
        if kind == "drop":
            known = daily.loc[a["start"] : min(a["detected"] + pd.Timedelta(days=7), end)]
            kind = classify_drop(known, hourly, a["start"], a["reference"])
        if a["direction"] < 0 and snowfall_cm is not None:
            lookback = a["start"] - pd.Timedelta(days=cfg["snow_lookback_days"])
            if snowfall_cm.loc[lookback : a["start"]].sum() >= cfg["snow_min_cm"]:
                kind = "snow"
        rows.append(
            {
                "start": a["start"],
                "detected": a["detected"],
                "end": a["end"],
                "kind": kind,
                "reference": round(a["reference"], 4),
                "mean_ratio": round(float(days["ratio"].mean()), 4),
                "lost_kwh_per_kwp": round(
                    float((days["expected"] * a["reference"] - days["actual"]).sum()), 3
                ),
            }
        )
    return pd.DataFrame(rows) if rows else _empty_alerts()


def classify_drop(
    days: pd.DataFrame, hourly: pd.DataFrame, start: pd.Timestamp, reference: float
) -> str:
    """Cause of a drop from its shape (see module docstring)."""
    cfg = load_monitoring_config()["faults"]
    ratios = days["ratio"].dropna()
    if ratios.empty:
        return "partial_loss"
    if ratios.median() < 2 * cfg["dead_ratio"]:
        return "dead_inverter"

    # shading: compare each hour of day with its own healthy level before the alert
    before = hourly.loc[
        start - pd.Timedelta(days=cfg["reference_days"]) : start - pd.Timedelta(days=1)
    ]
    during = hourly.loc[days.index[0] : days.index[-1]]
    if len(before) >= cfg["min_reference_days"] and len(during) >= 3:
        drop = 1 - during.median() / before.median()
        drop = drop[before.count() >= cfg["min_reference_days"] // 2].dropna()
        if (
            not drop.empty
            and drop.max() >= cfg["shading_hour_drop"]
            and drop.median() <= cfg["shading_other_hours_max"]
        ):
            return "shading"

    # soiling: the deficit grew gradually
    deficit = (reference - ratios).to_numpy()
    if len(deficit) >= 6:
        first, last = deficit[:3].mean(), deficit[-3:].mean()
        if last > 0 and first < cfg["soiling_start_end_ratio"] * last:
            return "soiling"
    return "partial_loss"
