# Phase 6: MLflow tracking and model registry

The first piece of the MLOps layer. Before it, `scripts/train_models.py` overwrote
`models/` and `metrics.json` on every run: there was no history, no way to compare two
runs, and nothing said which model the API should serve. Now every training session is
recorded, and a registry decides which model version is the "champion".

## What was built

| File | What it does |
|---|---|
| `src/solarops/models/tracking.py` | Runs the training (unchanged `train_all`), then logs it: one **parent run** per session, one **child run** per model. |
| `src/solarops/models/registry.py` | Registers the served models and applies the **promotion rule** that moves the `champion` alias. |
| `scripts/train_models.py` | Tracks by default; `--no-track` trains without MLflow. Prints what the registry decided. |
| `configs/models.yaml` | New `mlflow:` (store, experiment) and `registry:` (names, alias, rule) sections. |
| `tests/test_tracking.py` | 7 tests on a temporary SQLite store: logging, curves, promotion rule, registry, loading the champion back. |

**What one training session leaves in MLflow:**

```
experiment "solarops-training"
  run "train 2026-12-24 15:51 UTC"            tags: git_commit, git_dirty, sites
     run "pvdaq_4_performance_weather_sensors"  (one per model, 12 in total)
        params   lgbm.learning_rate, lgbm.num_leaves, ..., site, feature_set,
                 train_start, train_end, train_rows, physics_scale, n_features
        metrics  model_rmse_pct, physics_rmse_pct, clearsky_rmse_pct, ... skill_vs_physics
                 model_rmse_pct_by_year        (a curve: one point per test year)
                 model_rmse_pct_by_horizon     (forecast: one point per horizon, 1-48 h)
        tags     data_sha256 (fingerprint of the processed data file)
        artifacts model/ (MLflow LightGBM format + input schema), <name>.json,
                  predictions/<name>_oof.parquet or _test.parquet
     promotions.json                            what the registry decided

registry
  solarops-forecast              v1, v2, ...   @champion -> the version to serve
  solarops-performance-<site>    one per site (sensor feature set)
```

**The flow of `train_and_track`:** set up the store, open the parent run, call
`train_all()` (which writes `models/` as before), read each saved model back and log it
in a child run, register the configured models, apply the promotion rule, close the run.

## Key decisions and why

**Training code untouched; tracking reads the files it wrote.** `train.py` still knows
nothing about MLflow. `tracking.py` loads each saved model and its info JSON and logs
them. This keeps the hook the earlier phases left ("plain functions, files plus a
metrics JSON"), keeps `--no-track` trivial, and means Prefect (next step) can call
either function. The cost is reading the models back from disk: a few seconds.

**Local SQLite store, not `file:./mlruns`.** Recent MLflow versions retired the plain
file store, and the registry needs a database anyway. `mlflow.db` is one file, needs no
server, and is gitignored. Setting `MLFLOW_TRACKING_URI` (for example
`http://localhost:5000`) sends the same runs to a shared server with no code change.
That will be the setup once the app runs in Docker.

**Parent and child runs.** One session trains 12 models. A parent run groups them so you
can say "the session of commit X" and compare sessions. Child runs keep each model's
params and metrics separate, so the MLflow UI can sort and plot them.

**Curves with `step`.** RMSE per test year (performance) and per horizon (forecast) are
logged with `step=year` or `step=horizon`. MLflow then draws "error grows with the
horizon" as a chart, instead of 12 unrelated numbers.

**Data fingerprint as a tag.** Each child run stores the sha256 of the processed parquet
it trained on. Same code plus different data gives a different hash, so a change in
score can be traced to the data. DVC (next step) will version the data itself; the hash
is the bridge until then.

**Explicit `pip_requirements`.** MLflow normally guesses the model's dependencies by
loading it in a subprocess, which is slow on Windows. Only LightGBM is needed to load
the model, so it is given directly.

**Aliases, not stages.** MLflow's old fixed stages (Staging, Production, Archived) are
deprecated. An alias is a movable label on a version: `models:/solarops-forecast@champion`
always loads whichever version currently holds it. Rolling back means moving the alias.

**What gets registered.** Only what is served or used downstream:
- `solarops-forecast` = `dataprize_2107_forecast_nolag`, the model `/forecast` uses (the
  lag version needs past power, which the API doesn't have at a new location).
- `solarops-performance-<site>` = the sensor feature set, the best performance model.
  The other 6 models are tracked (for comparison) but not registered.

**The promotion rule** (`registry.should_promote`, settings in `configs/models.yaml`):
1. The new model must beat the physics baseline (`skill_vs_physics > 0`). A model that
   loses to pvlib alone is never served, even as the first version.
2. Its test RMSE must be lower than the current champion's. A tie is not enough, so
   re-running the same training (same seed, same data) does not move the alias.

A version that fails stays registered with a `promotion` tag saying why, which shows in
the MLflow UI.

**The API still loads from `models/`.** You chose not to have the API read from the
registry yet. It works offline and in tests with no MLflow store. Loading
`registry.champion_uri("solarops-forecast")` comes with the Docker/deploy step, when a
shared MLflow server exists.

## Results

First tracked training session (2026-12-24, all sites): **3.1 minutes**, the same time
as Phase 3 training plus a few seconds of logging. The scores are identical to Phase 3:
the seed is fixed, so tracking changed nothing in the models.

| What | Count / value |
|---|---|
| Runs | 13 (1 session + 12 models) |
| Registered models | 6, each at version 1 with `@champion` |
| Store size | `mlflow.db` 1.4 MB, `mlartifacts/` 24 MB |
| Tests | 7 new, 132 in total, all passing |

The 6 champions and the scores they were promoted on (test RMSE in % of capacity):

| Registered model | RMSE | Physics alone | Skill vs physics |
|---|---|---|---|
| solarops-forecast (2107, no lags, 2025 holdout) | 10.29 | 10.93 | +0.06 |
| solarops-performance-pvdaq_4 | 3.77 | 13.60 | +0.72 |
| solarops-performance-pvdaq_1418 | 2.56 | 7.77 | +0.67 |
| solarops-performance-pvdaq_1423 | 4.53 | 8.95 | +0.49 |
| solarops-performance-dataprize_2107 | 5.67 | 9.18 | +0.38 |
| solarops-performance-pvdaq_1403 | 20.51 | 22.06 | +0.07 |

All six pass the rule, because the first version only has to beat physics. pvdaq_1403
barely does (mostly missing data, see Phase 3); the rule would block a retrain that
falls below physics.

The forecast run's per-horizon curve in the MLflow UI shows the expected shape: RMSE
9.7 % at 1-6 h, 10.5 % at 9-24 h, 10.7 % at 30-48 h. The steps match the three weather
sources (short-range, day-1 and day-2 forecasts).

## Limitations and known issues

- **The comparison is only fair on the same test data.** The rule compares test RMSE
  across sessions. If the test period or the data changes (new year of data), RMSEs are
  measured on different hours. The fair fix is to score the champion and the candidate
  on the same new test set during promotion; that belongs to the automated retraining
  step.
- **Local and single-user.** `mlflow.db` lives on one laptop. Teammates or a deployed API
  need a tracking server with a database and shared artifact storage (S3/GCS).
- **`metrics.json` and `models/` still exist** next to MLflow. They are what the API and
  monitoring read today. Two sources of truth, until serving moves to the registry.
- **Performance models are scored by yearly cross-validation, forecast by a 2025 holdout.**
  Both are logged under the same metric names; read `model_kind` before comparing.
- **No tracking of the monitoring run** (alerts, soiling). Only model training is tracked.

## Interview questions

1. **What is the difference between experiment tracking and a model registry?**
   Tracking records every run: its params, metrics and files, so runs can be compared and
   reproduced. The registry is a curated list of named models with versions and aliases
   that says which version is deployed. Many runs, few registered versions.

2. **How do you decide which model goes to production?**
   An automatic rule in code: it must beat the physics baseline and have a lower test
   RMSE than the current champion. Then it gets the `champion` alias. The serving code
   loads `models:/name@champion`, so it never needs a version number.

3. **Why aliases instead of Staging/Production stages?**
   Stages are deprecated in MLflow and fixed to a few names. Aliases are free labels,
   several per model, and moving one is an instant, reversible deployment or rollback.

4. **How would you reproduce a model from six months ago?**
   Its run has the git commit (code), the sha256 of the training data, every parameter,
   and the model file itself. Check out the commit, get the data with that hash (DVC
   will make that one command), and retrain with the logged params, or just load the
   logged model.

5. **Why log metrics per horizon with a step?**
   Forecast error grows with the horizon, and the skill over persistence is largest at
   long horizons. Logging the per-horizon RMSE as a curve shows that shape in the UI,
   and makes it easy to see if a new model is better at 1 h but worse at 48 h.

## Try it yourself

```powershell
uv run python scripts/train_models.py
uv run python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open http://localhost:5000:
- **Experiments → solarops-training:** expand a session to see its 12 models. Select
  two child runs and press **Compare**.
- **A forecast child run → Model metrics:** the `model_rmse_pct_by_horizon` chart.
- **Models:** `solarops-forecast` and its versions; the `champion` alias and the
  `promotion` tag that explains each decision.

Run the training a second time: new versions appear, but the champion does not move,
because the same seed and data give the same RMSE (a tie is not a win).
