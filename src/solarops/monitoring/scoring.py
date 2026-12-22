"""Score the fault detector with injected faults (known answers).

For each site and fault kind: pick random healthy windows in the real data, inject one
synthetic fault, run the detector on the window, and compare with the truth. The same
windows without injection give the false-alarm rate.

  recall          share of injected faults with an alert overlapping them
  precision       true alerts / all alerts raised from the fault start to the window end
  delay           days from the fault start to the alert
  cause accuracy  share of detected faults given the right cause
  false alarms    alerts per site-year on the windows without injection

Real faults hidden in "healthy" windows count as false alarms here, so precision and
the false-alarm rate are pessimistic. Snow alerts are not counted as false alarms: they
are real, explained losses (the panels were covered), not detector mistakes.
"""

from typing import Any

import numpy as np
import pandas as pd

from solarops.config import Site, get_site
from solarops.monitoring.faults import KINDS, FaultEvent, apply_fault, detect, random_event
from solarops.monitoring.signals import (
    daily_signal,
    daily_weather,
    hourly_ratio_table,
    load_expected,
    load_monitoring_config,
)


def candidate_starts(daily: pd.DataFrame, before: int, span: int) -> list[pd.Timestamp]:
    """Days where a window [day - before, day + span) lies inside the data, has a daily
    ratio on >= 70% of days, and looks healthy before the start (median ratio 0.9-1.1)."""
    ratio = daily["ratio"]
    out = []
    for day in ratio.index[before : len(ratio) - span + 1]:
        window = ratio.loc[day - pd.Timedelta(days=before) : day + pd.Timedelta(days=span - 1)]
        history = ratio.loc[day - pd.Timedelta(days=before) : day - pd.Timedelta(days=1)]
        if window.notna().mean() >= 0.7 and 0.9 <= history.median() <= 1.1:
            out.append(day)
    return out


def productive_hours(pred: pd.DataFrame, site: Site) -> list[int]:
    """Local hours that are usable on most days (where shading would be noticed)."""
    table = hourly_ratio_table(pred, site)
    coverage = table.notna().mean()
    return sorted(int(h) for h in coverage[coverage >= 0.5].index)


def window_of(pred: pd.DataFrame, start: pd.Timestamp, before: int, span: int) -> pd.DataFrame:
    """Hours of the local-date window, with a day of margin (local vs UTC dates)."""
    first = (start - pd.Timedelta(days=before + 1)).tz_localize("UTC")
    last = (start + pd.Timedelta(days=span + 1)).tz_localize("UTC")
    return pred.loc[first:last]


def score_event(
    pred: pd.DataFrame, site: Site, event: FaultEvent, snow: pd.Series, window_end: pd.Timestamp
) -> dict[str, Any]:
    """Run the detector with and without the fault on one window."""
    grace = pd.Timedelta(days=load_monitoring_config()["injection"]["grace_days"])
    zone_days = (window_end - event.start).days

    def alerts_in_zone(df: pd.DataFrame) -> pd.DataFrame:
        alerts = detect(df, site, snow)
        return alerts[(alerts["detected"] >= event.start) & (alerts["detected"] < window_end)]

    injected = alerts_in_zone(apply_fault(pred, site, event))
    real_snow = injected["kind"] == "snow"
    matches = injected[
        (injected["detected"] <= event.end + grace)
        & (injected["end"].isna() | (injected["end"] > event.start))
    ]
    hit = matches.iloc[0] if len(matches) else None
    clean = alerts_in_zone(pred)
    return {
        "kind": event.kind,
        "start": event.start,
        "duration_days": (event.end - event.start).days,
        "size": event.loss or event.rate_pct_per_day,
        "detected": hit is not None,
        "delay_days": (hit["detected"] - event.start).days if hit is not None else np.nan,
        "predicted_kind": hit["kind"] if hit is not None else None,
        "false_alerts": int((~real_snow).sum())
        - (1 if hit is not None and hit["kind"] != "snow" else 0),
        "clean_alerts": int((clean["kind"] != "snow").sum()),
        "zone_days": zone_days,
    }


def score_site(site_id: str, feature_set: str) -> pd.DataFrame:
    """Injected-fault results for one site: one row per event."""
    cfg = load_monitoring_config()["injection"]
    site = get_site(site_id)
    pred = load_expected(site_id, feature_set)
    snow = daily_weather(site)["snowfall_cm"]
    daily = daily_signal(pred, site)
    hours = productive_hours(pred, site)
    rng = np.random.default_rng(cfg["seed"])
    before, after = cfg["window_before_days"], cfg["window_after_days"]
    rows = []
    for kind in KINDS:
        longest = cfg["kinds"][kind]["duration_days"][1]
        starts = candidate_starts(daily, before, longest + after)
        picks = rng.choice(
            len(starts), size=min(cfg["events_per_kind"], len(starts)), replace=False
        )
        for i in sorted(picks):
            start = starts[i]
            event = random_event(kind, start, rng, hours)
            window_end = event.end + pd.Timedelta(days=after)
            window = window_of(pred, start, before, (window_end - start).days)
            rows.append(score_event(window, site, event, snow, window_end))
    out = pd.DataFrame(rows)
    out.insert(0, "feature_set", feature_set)
    out.insert(0, "site", site_id)
    return out


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Recall, precision, delay and cause accuracy per feature set and kind (+ 'all')."""
    rows = []
    for feature_set, by_set in results.groupby("feature_set"):
        groups = [*by_set.groupby("kind"), ("all", by_set)]
        for kind, g in groups:
            detected = g[g["detected"]]
            true_alerts = int(g["detected"].sum())
            rows.append(
                {
                    "feature_set": feature_set,
                    "kind": kind,
                    "events": len(g),
                    "recall": round(g["detected"].mean(), 3),
                    "precision": round(
                        true_alerts / max(true_alerts + int(g["false_alerts"].sum()), 1), 3
                    ),
                    "median_delay_days": detected["delay_days"].median(),
                    "cause_accuracy": round(
                        float((detected["predicted_kind"] == detected["kind"]).mean()), 3
                    )
                    if len(detected)
                    else np.nan,
                    "false_alarms_per_year": round(
                        g["clean_alerts"].sum() / g["zone_days"].sum() * 365, 2
                    ),
                }
            )
    return pd.DataFrame(rows).set_index(["feature_set", "kind"])
