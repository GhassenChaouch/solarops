"""Run Phase 4 monitoring (faults, soiling, cleaning) and print a summary.

Usage (from the repo root, after scripts/train_models.py):
    uv run python scripts/run_monitoring.py

Writes data/processed/monitoring/ (see src/solarops/monitoring/run.py).
"""

import json

import pandas as pd

from solarops.monitoring.run import run_all

if __name__ == "__main__":
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    paths = run_all()
    alerts = pd.read_csv(paths["alerts"])
    print("\nAlerts per site and cause")
    print(pd.crosstab(alerts["site"], alerts["kind"]))
    print("\nInjected-fault detection")
    print(pd.read_csv(paths["fault_summary"]).to_string(index=False))
    print("\nSoiling rate, % of output per day (weather-only expectation)")
    for site, r in json.loads(paths["soiling"].read_text()).items():
        rate, ci, n = r["rate_pct_per_day"], r["ci90"], r["periods"]
        print(f"  {site:16s} {rate:+.3f}  90% CI {ci}  ({n} dry periods)")
    print("\nCleaning strategies (10 kWp, sourced prices), TND per year")
    backtest = pd.read_csv(paths["cleaning_backtest"])
    print(backtest.pivot_table(index="site", columns="strategy", values="total_tnd_per_year"))
    print("\nCleaning plan")
    print(pd.read_csv(paths["cleaning_plan"]).to_string(index=False))
