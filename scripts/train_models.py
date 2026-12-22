"""Train and evaluate the Phase 3 models; print a summary table.

Usage (from the repo root, after scripts/build_processed.py):
    uv run python scripts/train_models.py                    # every site
    uv run python scripts/train_models.py dataprize_2107     # one site

Writes models/ (see src/solarops/models/train.py).
"""

import sys

import pandas as pd

from solarops.models.train import train_all


def summary(all_metrics: dict) -> None:
    rows = []
    for site_id, sets in all_metrics["performance"].items():
        for feature_set, report in sets.items():
            m = report["metrics"]
            rows.append(
                {
                    "site": site_id,
                    "features": feature_set,
                    "model": m["model"]["rmse_pct"],
                    "physics": m["physics"]["rmse_pct"],
                    "clearsky": m["clearsky"]["rmse_pct"],
                    "skill_vs_physics": report["skill_vs_physics"],
                }
            )
    print("\nPerformance model, RMSE as % of capacity (valid daytime hours, yearly CV)")
    print(pd.DataFrame(rows).to_string(index=False))

    for site_id, report in all_metrics["forecast"].items():
        rows = []
        for h, block in [("all", report["all_horizons"]), *report["by_horizon"].items()]:
            m = block["metrics"]
            rows.append(
                {
                    "horizon_h": h,
                    "model": m["model"]["rmse_pct"],
                    "physics": m["physics"]["rmse_pct"],
                    "persistence": m["persistence"]["rmse_pct"],
                    "clearsky": m["clearsky"]["rmse_pct"],
                    "optimistic": m["model_optimistic"]["rmse_pct"],
                    "skill_vs_persistence": block["skill_vs_persistence"],
                }
            )
        print(f"\nForecast model {site_id}, RMSE % of capacity, test {report['test_period']}")
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    summary(train_all(sys.argv[1:] or None))
