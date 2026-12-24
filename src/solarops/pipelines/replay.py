"""Replay simulator: historical data fed back one day at a time, as if it were live (Phase 8).

PVDAQ is historical only. To run (and demo) daily monitoring, each replay site replays
its last `days` days (configs/pipelines.yaml) behind a virtual clock:

    init_replay()     train a REPLAY MODEL per site on data before the replay start only,
                      score the `history_days` before the start (the "already known" past),
                      optionally plan one synthetic fault per site, set the clock to day 0
    advance_clock()   day 0 -> 1 -> 2 ...: each site's "today" moves one local day
    ingest_batch()    today's hourly rows land in batches/<site>/<date>.parquet, checked
                      with the Pandera schema (what a data logger upload would be)
    score_batch()     expected power from the replay model, injected fault if planned,
                      appended to expected/<site>.parquet
    detect_alerts()   the Phase 4 detector on the trailing window; new alerts are merged
                      into alerts.csv with the virtual day they were first seen

Why a replay model: the Phase 3 performance models were trained on every valid hour,
including the replay year. Judging those days with them would be leakage: the model
would already "know" them. The replay model stops before the replay start.

Everything is in data/live/ (gitignored). Plain functions: flows.py wraps them in Prefect.
"""

import json
import shutil
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from solarops.config import CONFIG_DIR, Site, data_path, get_site
from solarops.features.build import target_kw_per_kwp
from solarops.models import lgbm
from solarops.models.baseline import clearsky_kw_per_kwp, fit_scale, physics_baseline
from solarops.models.performance import FeatureSet, performance_features, train_final
from solarops.monitoring.faults import KINDS, FaultEvent, apply_fault, detect, random_event
from solarops.monitoring.scoring import productive_hours
from solarops.monitoring.signals import local_dates
from solarops.validation import schemas

ALERT_COLUMNS = [
    "site",
    "kind",
    "start",
    "detected",
    "end",
    "first_seen",
    "mean_ratio",
    "lost_kwh_per_kwp",
    "lost_kwh",
]


def load_pipeline_config(path: Path = CONFIG_DIR / "pipelines.yaml") -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- paths, state
@dataclass(frozen=True)
class ReplayPaths:
    live: Path  # clock, batches, expected power, alerts
    models: Path  # replay models (wiped with `live` on a new replay)

    @classmethod
    def from_config(cls) -> "ReplayPaths":
        live = data_path("data") / load_pipeline_config()["replay"]["output_dir"]
        return cls(live, live / "models")

    @property
    def state(self) -> Path:
        return self.live / "state.json"

    @property
    def alerts(self) -> Path:
        return self.live / "alerts.csv"

    def batch(self, site_id: str, day: date) -> Path:
        return self.live / "batches" / site_id / f"{day.isoformat()}.parquet"

    def expected(self, site_id: str) -> Path:
        return self.live / "expected" / f"{site_id}.parquet"


@dataclass
class ReplayState:
    """The virtual clock. Day 0: nothing replayed yet; day N: each site's Nth day is in."""

    day: int
    feature_set: str
    sites: dict[str, dict[str, str]]  # site -> {"start": iso date, "end": iso date}
    faults: dict[str, dict[str, Any]] = field(default_factory=dict)  # site -> FaultEvent

    def today(self, site_id: str) -> date | None:
        """The site's current replay day, or None before day 1 / after its last day."""
        window = self.sites[site_id]
        today = date.fromisoformat(window["start"]) + timedelta(days=self.day - 1)
        if self.day < 1 or today > date.fromisoformat(window["end"]):
            return None
        return today

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, default=str), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ReplayState":
        if not path.exists():
            raise FileNotFoundError(f"no replay state at {path}: run init_replay first")
        return cls(**json.loads(path.read_text(encoding="utf-8")))


# --------------------------------------------------------------------------- data helpers
@lru_cache(maxsize=16)
def _read_parquet(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


def read_processed(site_id: str) -> pd.DataFrame:
    """data/processed/<site>.parquet, cached while the file does not change."""
    path = data_path("processed") / f"{site_id}.parquet"
    return _read_parquet(str(path), path.stat().st_mtime)


def local_day_index(index: pd.DatetimeIndex, site: Site) -> pd.Series:
    return pd.Series(local_dates(index, site), index=index)


def replay_window(df: pd.DataFrame, site: Site, days: int) -> tuple[date, date]:
    """The last `days` local days that have production data: (first, last)."""
    with_power = df.index[df["ac_power_w"].notna()]
    last = local_dates(with_power, site)[-1]
    return last - timedelta(days=days - 1), last


def rows_between(df: pd.DataFrame, site: Site, first: date, last: date) -> pd.DataFrame:
    """Rows whose local date is in [first, last]."""
    days = local_day_index(df.index, site)
    return df[(days >= first) & (days <= last)]


def local_midnight_utc(day: date, site: Site) -> pd.Timestamp:
    return pd.Timestamp(day).tz_localize(site.timezone).tz_convert("UTC")


# --------------------------------------------------------------------------- replay model
def train_replay_model(
    df: pd.DataFrame, site: Site, feature_set: FeatureSet, before: pd.Timestamp
) -> tuple[Any, dict[str, Any]]:
    """Performance model trained only on hours before `before` (UTC). Also stores the
    clear-sky scale, which the detector needs to recognize clear days."""
    past = df[df.index < before]
    booster, info = train_final(past, site, feature_set)
    target = target_kw_per_kwp(past, site)
    rows = past["is_valid"] & target.notna()
    clearsky = clearsky_kw_per_kwp(past.index, site)
    info.update(
        {
            "model": "performance_replay",
            "trained_before": str(before),
            "clearsky_scale": fit_scale(clearsky[rows], target[rows]),
        }
    )
    return booster, info


def score_hours(df: pd.DataFrame, site: Site, booster: Any, info: dict[str, Any]) -> pd.DataFrame:
    """Expected vs actual power per kWp, the input of the Phase 4 detector.

    Columns: actual, expected, physics, clearsky, is_valid, snowfall_cm. Expected power is
    0 at night (the detector ignores hours with little expected power anyway).
    """
    features = performance_features(df, site, info["feature_set"])
    base = physics_baseline(features, info["physics_scale"])
    expected = lgbm.predict(booster, features, base).fillna(0.0)
    night = df["flag_night"].astype(bool)
    return pd.DataFrame(
        {
            "actual": target_kw_per_kwp(df, site),
            "expected": expected.where(~night, 0.0),
            "physics": base.where(~night, 0.0),
            "clearsky": clearsky_kw_per_kwp(df.index, site) * info["clearsky_scale"],
            "is_valid": df["is_valid"].astype(bool),
            "snowfall_cm": df["snowfall_cm"],
        },
        index=df.index,
    )


def model_name(site_id: str, feature_set: str) -> str:
    return f"{site_id}_performance_{feature_set}"


# --------------------------------------------------------------------------- faults
def fault_to_dict(event: FaultEvent) -> dict[str, Any]:
    return {**asdict(event), "start": str(event.start.date()), "end": str(event.end.date())}


def fault_from_dict(raw: dict[str, Any]) -> FaultEvent:
    return FaultEvent(
        kind=raw["kind"],
        start=pd.Timestamp(raw["start"]),
        end=pd.Timestamp(raw["end"]),
        loss=raw.get("loss", 0.0),
        rate_pct_per_day=raw.get("rate_pct_per_day", 0.0),
        hours=tuple(raw.get("hours", ())),
    )


def days_with_data(df: pd.DataFrame, site: Site) -> set[date]:
    """Local days with at least 3 valid hours of measured power (the detector's minimum)."""
    valid = df["ac_power_w"].notna() & df["is_valid"].astype(bool)
    counts = pd.Series(local_dates(df.index[valid], site)).value_counts()
    return set(counts[counts >= 3].index)


def plan_fault(
    start: date,
    history: pd.DataFrame,
    site: Site,
    rng: np.random.Generator,
    available: set[date],
) -> FaultEvent:
    """One synthetic fault of a random kind, starting on a random early replay day that
    is followed by enough data to see it (real sites have long gaps)."""
    cfg = load_pipeline_config()["replay"]["inject"]
    kind = str(rng.choice(KINDS))
    candidates = [
        start + timedelta(days=offset)
        for offset in range(cfg["earliest_day"], cfg["latest_day"] + 1)
        if start + timedelta(days=offset) in available
        and sum(start + timedelta(days=offset + i) in available for i in range(30)) / 30
        >= cfg["min_coverage"]
    ]
    if not candidates:
        candidates = [start + timedelta(days=cfg["earliest_day"])]
    first = candidates[int(rng.integers(len(candidates)))]
    day_hours = productive_hours(history, site) or list(range(10, 16))
    return random_event(kind, pd.Timestamp(first), rng, day_hours)


# --------------------------------------------------------------------------- the steps
def init_replay(
    paths: ReplayPaths | None = None, sites: list[str] | None = None, inject: bool = False
) -> ReplayState:
    """Start a new replay: wipes data/live/, trains the replay models, scores the history."""
    cfg = load_pipeline_config()["replay"]
    paths = paths or ReplayPaths.from_config()
    feature_set: FeatureSet = cfg["feature_set"]
    if paths.live.exists():
        shutil.rmtree(paths.live)
    rng = np.random.default_rng(cfg["inject"]["seed"])
    state = ReplayState(day=0, feature_set=feature_set, sites={})
    for site_id in sites or cfg["sites"]:
        site = get_site(site_id)
        df = read_processed(site_id)
        start, end = replay_window(df, site, cfg["days"])
        before = local_midnight_utc(start - timedelta(days=cfg["gap_days"]), site)
        booster, info = train_replay_model(df, site, feature_set, before)
        lgbm.save(booster, paths.models, model_name(site_id, feature_set), info)
        known = rows_between(
            df, site, start - timedelta(days=cfg["history_days"]), start - timedelta(days=1)
        )
        history = score_hours(known, site, booster, info)
        paths.expected(site_id).parent.mkdir(parents=True, exist_ok=True)
        history.to_parquet(paths.expected(site_id))
        state.sites[site_id] = {"start": start.isoformat(), "end": end.isoformat()}
        # Problems already visible in the known history are not news on replay day 1:
        # log them as seen the day before the start.
        seed_day = start - timedelta(days=1)
        log, _ = merge_alerts(
            read_alerts(paths), detect_window(history, site), site_id, seed_day, site.capacity_kwp
        )
        write_alerts(paths, log)
        if inject:
            event = plan_fault(start, history, site, rng, days_with_data(df, site))
            state.faults[site_id] = fault_to_dict(event)
    state.save(paths.state)
    return state


def advance_clock(paths: ReplayPaths) -> ReplayState:
    state = ReplayState.load(paths.state)
    state.day += 1
    state.save(paths.state)
    return state


def ingest_batch(paths: ReplayPaths, state: ReplayState, site_id: str) -> pd.DataFrame | None:
    """Land today's rows for one site as a batch file, after the schema check.
    None when the site has no replay day today (finished)."""
    today = state.today(site_id)
    if today is None:
        return None
    site = get_site(site_id)
    batch = rows_between(read_processed(site_id), site, today, today)
    batch = schemas.processed.validate(batch)
    path = paths.batch(site_id, today)
    path.parent.mkdir(parents=True, exist_ok=True)
    batch.to_parquet(path)
    return batch


def score_batch(
    paths: ReplayPaths, state: ReplayState, site_id: str, batch: pd.DataFrame
) -> pd.DataFrame:
    """Expected power for the batch (+ the planned fault), appended to the site's history."""
    site = get_site(site_id)
    booster, info = lgbm.load(paths.models, model_name(site_id, state.feature_set))
    scored = score_hours(batch, site, booster, info)
    if site_id in state.faults:
        scored = apply_fault(scored, site, fault_from_dict(state.faults[site_id]))
    history = pd.read_parquet(paths.expected(site_id))
    combined = pd.concat([history, scored])
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    combined.to_parquet(paths.expected(site_id))
    return scored


def merge_alerts(
    existing: pd.DataFrame,
    found: pd.DataFrame,
    site_id: str,
    today: date,
    capacity_kwp: float,
    max_age_days: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge the detector's alerts of today into the alert log. Returns (log, new alerts).

    The detector reruns every day on a moving window, so it finds the same problem
    again and again, sometimes with a slightly different start, and its guess of the
    cause gets better over the first days (partial loss -> shading). A found alert is
    the same as a logged one of the same site and direction (a loss, or
    over-performance) if their periods overlap: the logged one is updated (cause, end,
    size; if it overlaps several, only the one with the closest start). Otherwise it is
    new and gets first_seen = today, but only if it was detected at most `max_age_days`
    ago: an older "detection" is the moving window rediscovering the past, not news.
    """
    log = existing.copy()
    new_rows = []
    for _, alert in found.iterrows():
        start, end = pd.Timestamp(alert["start"]), alert["end"]
        end = pd.Timestamp(end) if pd.notna(end) else pd.NaT
        up = alert["kind"] == "over_performance"
        same = (log["site"] == site_id) & ((log["kind"] == "over_performance") == up)
        logged_end = pd.to_datetime(log["end"])
        overlap = (
            same
            & (pd.to_datetime(log["start"]) <= (end if pd.notna(end) else pd.Timestamp.max))
            & (logged_end.isna() | (logged_end >= start))
        )
        values = {
            "kind": alert["kind"],
            "end": end,
            "mean_ratio": alert["mean_ratio"],
            "lost_kwh_per_kwp": alert["lost_kwh_per_kwp"],
            "lost_kwh": alert["lost_kwh_per_kwp"] * capacity_kwp,
        }
        detected = pd.Timestamp(alert["detected"])
        if overlap.any():
            # update only the closest logged alert: updating every overlapping one
            # would give several problems the same end and size
            gap = (pd.to_datetime(log.loc[overlap, "start"]) - start).abs()
            closest = gap.idxmin()
            for column, value in values.items():
                log.loc[closest, column] = value
        elif max_age_days is not None and detected < pd.Timestamp(today) - pd.Timedelta(
            days=max_age_days
        ):
            continue
        else:
            new_rows.append(
                {
                    "site": site_id,
                    "start": start,
                    "detected": detected,
                    "first_seen": pd.Timestamp(today),
                    **values,
                }
            )
    new = pd.DataFrame(new_rows, columns=ALERT_COLUMNS)
    if not new.empty:
        log = new if log.empty else pd.concat([log, new], ignore_index=True)
    return log[ALERT_COLUMNS], new


def read_alerts(paths: ReplayPaths) -> pd.DataFrame:
    if not paths.alerts.exists():
        return pd.DataFrame(columns=ALERT_COLUMNS)
    log = pd.read_csv(paths.alerts)
    for column in ("start", "detected", "end", "first_seen"):
        log[column] = pd.to_datetime(log[column])
    return log


def detect_alerts(paths: ReplayPaths, state: ReplayState, site_id: str) -> pd.DataFrame:
    """Run the detector on the trailing window up to today; returns today's new alerts."""
    cfg = load_pipeline_config()["replay"]
    today = state.today(site_id)
    if today is None:
        return pd.DataFrame(columns=ALERT_COLUMNS)
    site = get_site(site_id)
    pred = pd.read_parquet(paths.expected(site_id))
    window = rows_between(pred, site, today - timedelta(days=cfg["history_days"]), today)
    log, new = merge_alerts(
        read_alerts(paths),
        detect_window(window, site),
        site_id,
        today,
        site.capacity_kwp,
        max_age_days=cfg["new_alert_max_age_days"],
    )
    write_alerts(paths, log)
    return new


def detect_window(pred: pd.DataFrame, site: Site) -> pd.DataFrame:
    """The Phase 4 detector on a scored window, with the window's own snowfall."""
    snowfall = pred["snowfall_cm"].groupby(local_dates(pred.index, site)).sum(min_count=1)
    snowfall.index = pd.DatetimeIndex(snowfall.index, name="date")
    return detect(pred, site, snowfall)


def write_alerts(paths: ReplayPaths, log: pd.DataFrame) -> None:
    paths.alerts.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(paths.alerts, index=False)
