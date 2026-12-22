# Phase 3: features and models

## What was built

| Module | What it does |
|---|---|
| `features/build.py` | `build_features(df, site, source)`: one feature table from any weather source (`observed`, `hfc`, `d1`, `d2`). Columns: weather, sun position, angle of incidence, clear-sky irradiance and clear-sky index, pvlib physics power, and hour/day-of-year as sin/cos. It never reads power. `add_power_lags` adds past power known at forecast issue time. Used for training now, and by the API in Phase 5. |
| `models/baseline.py` | Three baselines, all in power per kWp: **physics** (pvlib, with one scale factor fitted on the training data), **clear sky** (physics on a cloudless sky) and **persistence** (same hour on the latest day known). |
| `models/evaluate.py` | Errors as % of capacity (MAE, RMSE, bias), the skill score, and time splits with a gap: expanding yearly splits and a holdout year. |
| `models/lgbm.py` | Training, prediction, saving and loading. A saved model is LightGBM's text file plus a JSON of what serving needs: feature list, weather source, physics scale and training period. |
| `models/performance.py` | **Observed** weather → the power a healthy system should make. Trained on valid hours only, with no past power. Two feature sets: Open-Meteo weather only, or plus the site's own irradiance and module-temperature sensors. |
| `models/forecast.py` | **Forecast** weather → power 1–48 h ahead. One model for all horizons, with the horizon as a feature. |
| `models/train.py` + `scripts/train_models.py` | Trains everything and writes the `models/` folder: model files, predictions and `metrics.json`. |
| `configs/models.yaml` | LightGBM parameters, sites, horizons, split dates and the weather source allowed per horizon. |
| `notebooks/02_models.ipynb` | Results and figures, saved in `docs/figures/phase3/`. |

Run it all with:

```
uv run python scripts/train_models.py
```

It takes about 7 minutes. The `models/` folder is gitignored: model files belong to DVC or MLflow, which you'll set up.

## Key decisions and why

**The models learn a correction to physics, not power from scratch.** The target given to
LightGBM is *measured − calibrated physics*. I tested both ways on all 5 sites with the
same yearly splits (RMSE, % of capacity, weather-only features):

| Site | Physics | LightGBM on power | LightGBM on the correction |
|---|---|---|---|
| 1423 | 8.95 | 9.77 | 9.17 |
| 1418 | 7.77 | 7.21 | **6.79** |
| 1403 | 22.06 | 22.36 | 22.11 |
| 4 | 13.60 | 12.23 | **11.90** |
| 2107 | 9.18 | 9.84 | **8.50** |

Trees can't extrapolate and have to rebuild the whole sun-and-geometry curve from data.
Starting from physics, they only learn what physics gets wrong, such as morning vs
afternoon differences, clipping and temperature, which is a much easier job. This is
often called "physics-informed" or hybrid modelling.

**Strong regularization.** Hourly weather errors are large: a cloud that Open-Meteo puts
at the wrong hour is noise the model can't explain. A flexible model memorizes that noise.
Settings: 15 leaves, at least 300 rows per leaf, L2 = 10, learning rate 0.03.

**Two feature sets for the performance model.**
- `weather` works at any site, including a new Tunisian install with no sensors.
- `weather_sensors` adds the site's own plane-of-array sensor. It is far better, but
  only where a pyranometer exists.

Phase 4 can use either, depending on the site.

**No past power in the performance model.** Its output is "what a healthy system would
make". If it saw yesterday's output during a fault, it would learn the fault and stop
flagging it.

**The forecast model's weather is matched to its horizon.**

| Horizon | Weather source | Lead time of that forecast |
|---|---|---|
| ≤ 6 h | short-range historical forecasts | ~0–6 h |
| ≤ 24 h | the run from the day before (`_d1`) | ~24–30 h |
| ≤ 48 h | the run from two days before (`_d2`) | ~48–54 h |

The lead time is always at least the horizon. That's slightly pessimistic, and safe.
Past power is only used up to the issue time (t − h).

**Train on old forecasts, test on honest ones.**
- **Training (2017–2024):** day-1 and day-2 forecasts only exist from March 2024, so
  earlier training rows fill them in with the short-range historical forecasts. These
  are still real forecasts, never observed weather.
- **Test (2025):** always uses the honest source for each horizon.
- **Gap:** 48 h between train and test.

**One model per site.** The sites differ too much: desert, Florida, Colorado snow, and
an 893 kW plant next to 1–42 kW systems.

## Results

**Performance model**, RMSE as % of capacity, valid daytime hours, yearly
cross-validation:

| Site | Physics | Model (weather) | Model (weather + sensors) | Skill vs physics (sensors) |
|---|---|---|---|---|
| 1423 (NV) | 8.95 | 9.17 | **4.53** | 0.49 |
| 1418 (NV) | 7.77 | 6.79 | **2.56** | 0.67 |
| 1403 (FL) | 22.06 | 22.11 | 20.51 | 0.07 |
| 4 (CO) | 13.60 | 11.90 | **3.77** | 0.72 |
| 2107 (CA) | 9.18 | 8.50 | **5.67** | 0.38 |

- **With weather only**, the model is no better or only a little better than calibrated
  physics. The limit is the input: hourly reanalysis weather can't place individual
  clouds.
- **With the site's sensor**, the error drops 2–3 times. For fault detection, a
  pyranometer on site matters more than the choice of model.
- **1403 is not a model failure.**
  - In the healthy years the error is 5% (2017) and 4.8% (2020).
  - The out-of-fold "measured / expected" ratio shows the real story:
    - about **0.5 for 5 months** (Oct 2018 to Mar 2019), a half-power fault;
    - about **1.2 in late 2019**, probably a sensor problem.
  - The Phase 2 cleaning didn't flag these hours, so they count as "valid".
  - The performance model already reveals what Phase 4 has to detect (figure
    `performance_1403_ratio.png`).

**Forecast model**, site 2107, test year 2025. RMSE as % of capacity; skill is measured
against each baseline:

| Horizon | Model | Physics | Persistence | Clear sky | Optimistic* |
|---|---|---|---|---|---|
| 1–6 h | 9.1–9.3 | 10.6 | 14.6 | 14.0 | same |
| 9–24 h | 10.1 | 10.9 | 14.6 | 14.0 | 9.4 |
| 30–48 h | 10.5–10.6 | 11.3 | 16.7 | 14.0 | 9.6 |
| **All** | **9.99** | 10.93 | 15.33 | 13.99 | 9.40 |

\* Optimistic: the same model fed short-range forecasts at every horizon. That's what
you'd report if you ignored lead times. The gap is about 1 point at 24–48 h.

- **Skill on all horizons together:** +0.09 vs physics, **+0.35 vs persistence**, +0.29
  vs clear sky.
- **The error barely grows with the horizon.** At 2107 most error comes from clouds that
  even a 1-hour-old forecast misses, and California is clear most of the year.
- **The top features of the correction model** are the sun's azimuth (morning vs
  afternoon), the last 24 h of power, the season and the clear-sky index.

## Limitations and known issues

- **Only one site has an honest day-ahead score (2107), on one test year.** Other
  climates (Tunisia!) have no measured power to test on.
- **Short horizons (1–6 h) are both optimistic and under-used.**
  - The short-range forecasts are stitched first hours of each run, so they're
    optimistic.
  - The model doesn't use the last hour's power, so it's not a true nowcast. A
    satellite or recent-power model would do better under 6 h.
- **"Valid" hours still contain unflagged faults** (1403 in 2018–19, the 2016 fault at
  1423). The performance model partly learns them as normal. Phase 4 can flag them and
  retrain on cleaner data.
- **There's no degradation trend.** Panels lose about 0.5% a year, and the models only
  absorb that through the expanding training window.
- **Air quality (dust, AOD) isn't used yet.** It only exists from August 2022. It matters
  for soiling in Phase 4.
- **No hyperparameter search.** The settings are reasonable defaults, checked once on all
  sites. Tuning belongs in your MLflow experiments.
- **The forecast model saved in `models/` is the one trained up to 2024.** Retraining on
  all the data is part of your retraining pipeline.

## Interview questions

1. **How did you prevent leakage in the forecast model?**
   - Only forecast weather is used, never observed.
   - For each horizon, only a forecast whose lead time is at least that horizon.
   - Past power is used only up to the issue time.
   - Train and test are split by time with a 48 h gap, and the test year is never seen
     in training.
   - I also report the "optimistic" score, to show how much ignoring lead times would
     have inflated the result.
2. **Why learn a correction to physics instead of predicting power directly?**
   - Physics already explains most of the signal: sun geometry, irradiance and
     temperature.
   - Trees can't extrapolate and would have to relearn all of that.
   - Learning only the residual beat direct learning on 3 of 5 sites and tied on the
     others.
   - It also keeps the prediction physically sensible.
3. **Your ML model barely beats physics with weather-only input. Is that a failure?**
   - No. It's a finding: the limit is the weather data's hourly cloud accuracy.
   - With an on-site sensor the same model is 2–3 times better.
   - The business message is "install a pyranometer on large sites", not "tune the
     model more".
4. **Why can't the performance model use past power?**
   - It must describe a *healthy* system.
   - With lagged power, it would follow a fault instead of exposing it, and fault
     detection would see nothing.
5. **Why report skill scores and errors as % of capacity?**
   - An RMSE of 40 kW means nothing without the site's size. Per-kWp errors compare a
     1 kW and an 893 kW site.
   - Skill against persistence and physics shows whether the ML adds anything over
     simple methods.

## Try it yourself

1. In `configs/models.yaml`, change the forecast `sources` so that `hfc` covers up to
   48 h (delete the d1 and d2 lines). Rerun:

   ```
   uv run python scripts/train_models.py dataprize_2107
   ```

   Compare the 24–48 h RMSE with the table above. Why is the new number not a fair
   score?
2. In `src/solarops/models/performance.py`, `cross_validate` trains on
   `target.loc[train_rows]` with a `base`. Remove the base, in both `lgbm.train` and
   `lgbm.predict`, so the model learns power directly. Rerun for `pvdaq_4` and compare
   the `weather` RMSE (11.90 now). Undo the change afterwards.
