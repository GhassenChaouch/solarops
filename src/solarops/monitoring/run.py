"""Run all Phase 4 monitoring steps and write the results (hooks for the Phase 5 API).

Outputs in data/processed/monitoring/:
    alerts.csv               every alert on the measured sites (sensor-based expectation)
    fault_scores.parquet     one row per injected fault (both expectations)
    fault_summary.csv        recall, precision, delay, cause accuracy, false alarms
    soiling.json             soiling rate per measured site (+ validation on injected soiling)
    cleaning_backtest.csv    cleaning strategies compared on the Tunisian sites
    cleaning_cost_sweep.csv  rule vs never clean, for a range of visit prices
    cleaning_plan.csv        today's advice per Tunisian site (see `cleaning_plan`)

Plain functions without orchestration: a Prefect flow can call `run_all`.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from solarops.config import data_path, get_site, load_model_config, load_sites
from solarops.monitoring import cleaning
from solarops.monitoring.faults import detect
from solarops.monitoring.scoring import score_site, summarize
from solarops.monitoring.signals import (
    daily_signal,
    daily_weather,
    load_expected,
    load_monitoring_config,
)
from solarops.monitoring.soiling import estimate_rate, inject_rain_soiling


def output_dir() -> Path:
    path = data_path("processed") / "monitoring"
    path.mkdir(parents=True, exist_ok=True)
    return path


def measured_sites() -> list[str]:
    return list(load_model_config()["performance"]["sites"])


def simulated_sites() -> list[str]:
    return [s.id for s in load_sites().values() if s.kind == "simulated"]


def all_alerts() -> pd.DataFrame:
    feature_set = load_monitoring_config()["faults"]["feature_set"]
    parts = []
    for site_id in measured_sites():
        site = get_site(site_id)
        alerts = detect(
            load_expected(site_id, feature_set), site, daily_weather(site)["snowfall_cm"]
        )
        alerts.insert(0, "site", site_id)
        parts.append(alerts)
    return pd.concat(parts, ignore_index=True)


def fault_scores() -> pd.DataFrame:
    sites = load_monitoring_config()["injection"]["sites"]
    return pd.concat(
        [score_site(s, fs) for s in sites for fs in ["weather", "weather_sensors"]],
        ignore_index=True,
    )


def soiling_rates() -> dict[str, Any]:
    cfg = load_monitoring_config()["soiling"]
    out: dict[str, Any] = {}
    for site_id in measured_sites():
        site = get_site(site_id)
        rain = daily_weather(site)["precip_mm"]
        pred = load_expected(site_id, cfg["feature_set"])
        out[site_id] = estimate_rate(daily_signal(pred, site), rain)
        out[site_id]["validation"] = {
            str(rate): estimate_rate(
                daily_signal(inject_rain_soiling(pred, site, rain, rate), site), rain
            )["rate_pct_per_day"]
            for rate in [0.1, 0.3]
        }
    return out


def cleaning_plan() -> pd.DataFrame:
    """Advice per Tunisian site, as of `forecast_days` before the end of the data, with the
    real rain of the next days standing in for the forecast. Live advice (Phase 5) will
    use Open-Meteo's forecast instead."""
    rows = []
    for site_id in simulated_sites():
        site = get_site(site_id)
        s = cleaning.settings_for(site)
        energy, rain = cleaning.daily_energy_and_rain(site)
        today = rain.index[-1] - pd.Timedelta(days=s.forecast_days)
        loss = cleaning.current_loss(rain.loc[:today], s)
        recent = float(energy.loc[today - pd.Timedelta(days=13) : today].mean())
        forecast = rain.loc[today + pd.Timedelta(days=1) :]
        rows.append({"site": site_id, **cleaning.recommend(loss, recent, forecast, s, today)})
    return pd.DataFrame(rows)


def cleaning_cost_sweep() -> pd.DataFrame:
    """Rule + forecast vs never cleaning, for each visit price in the config: where is the
    break-even? (The visit price is the least certain input.)"""
    rows = []
    for cost in load_monitoring_config()["cleaning"]["sweep_visit_costs_tnd"]:
        for site_id in simulated_sites():
            bt = cleaning.backtest(get_site(site_id), visit_cost_tnd=cost)
            best = bt.set_index("strategy").loc["rule + 7-day rain forecast"]
            rows.append(
                {
                    "visit_cost_tnd": cost,
                    "site": site_id,
                    "cleanings_per_year": best["cleanings_per_year"],
                    "saving_vs_never_tnd_per_year": best["saving_vs_never_tnd_per_year"],
                }
            )
    return pd.DataFrame(rows)


def run_all() -> dict[str, Path]:
    out = output_dir()
    paths = {}
    alerts = all_alerts()
    paths["alerts"] = out / "alerts.csv"
    alerts.to_csv(paths["alerts"], index=False)

    scores = fault_scores()
    paths["fault_scores"] = out / "fault_scores.parquet"
    scores.to_parquet(paths["fault_scores"])
    paths["fault_summary"] = out / "fault_summary.csv"
    summarize(scores).to_csv(paths["fault_summary"])

    paths["soiling"] = out / "soiling.json"
    paths["soiling"].write_text(json.dumps(soiling_rates(), indent=2))

    backtest = pd.concat([cleaning.backtest(get_site(s)) for s in simulated_sites()])
    paths["cleaning_backtest"] = out / "cleaning_backtest.csv"
    backtest.to_csv(paths["cleaning_backtest"], index=False)
    paths["cleaning_cost_sweep"] = out / "cleaning_cost_sweep.csv"
    cleaning_cost_sweep().to_csv(paths["cleaning_cost_sweep"], index=False)
    paths["cleaning_plan"] = out / "cleaning_plan.csv"
    cleaning_plan().to_csv(paths["cleaning_plan"], index=False)
    return paths
