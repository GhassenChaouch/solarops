# Phase 5: API and dashboard

## What was built

Two programs on top of Phases 2–4. The **API** reads the models and monitoring outputs from
files and fetches live weather. The **dashboard** shows everything, and gets its data only
through the API.

| Module | What it does |
|---|---|
| `api/main.py` | FastAPI routes. They check the inputs, call a service function and map its errors to HTTP codes (404, 422, 503). |
| `api/schemas.py` | Pydantic models for every input and output, with units and meanings. They also appear in the docs at `/docs`. |
| `api/service.py` | The real work, as plain functions with no FastAPI in them. A Prefect flow or a notebook can call them too. |
| `api/store.py` | Where the API finds its files (models, processed data, monitoring outputs). Each file is loaded once and kept in memory. Tests swap in a small store. |
| `ingestion/openmeteo.py` → `fetch_live` | The latest forecast run, with up to 92 past days. It has its own disk cache that expires after 60 minutes. Failures raise `WeatherUnavailable`, which becomes a 503. |
| `models/forecast.py` | New **no-lag variant**: weather and physics only, no past power, so it works where there's no production history. |
| `quote.py` | The sales quote: pvlib on 5 years of ERA5 weather, STEG bands, net metering, subsidy and payback. Prices are in `configs/estimate.yaml`. |
| `dashboard/app.py` + `client.py` | Six Streamlit pages, plus a small HTTP client (`SOLAROPS_API_URL`). |

| Endpoint | Source of the answer |
|---|---|
| `GET /health`, `GET /sites` | Files present, site registry |
| `GET /expected` | Stored weather → **the training feature pipeline** → saved performance model |
| `GET /alerts` | `alerts.csv` from the Phase 4 run |
| `GET /cleaning` | Live: the last 92 days of rain (dust so far) and 7 days of rain forecast, then the Phase 4 rule |
| `GET /forecast` | Live ECMWF forecast → training feature pipeline → no-lag model, at any lat/lon |
| `POST /estimate` | ERA5 archive (cached) → pvlib → STEG bill → payback |

Run (from the repo root, two terminals):

```
uv run python -m uvicorn solarops.api.main:app --port 8000
uv run python -m streamlit run src/solarops/dashboard/app.py
```

Screenshots of each dashboard page are in `docs/figures/phase5/`.

## Key decisions and why

**The dashboard only talks to the API.** The alternative was to import the Python
functions directly, which would be faster to write. Going through the API means the two
can run and be deployed apart, in two Docker images, and the API is tested on its own.
The cost is about 50–300 ms per request, which is fine for a dashboard.

**Routes are thin, and the work is in `service.py`.** Routes only validate inputs and
shape outputs. Services are plain functions that raise ordinary exceptions:

- `LookupError` → 404
- `ValueError` → 422
- `WeatherUnavailable` → 503

So the logic can be tested without HTTP, and reused by a pipeline.

**One feature pipeline for training and serving.** `/expected` and `/forecast` call the
same `build_features` that training used. A test proves it: `/expected` returns exactly
the numbers that the training code gives for the same hours. Night is the only addition
at serving time (see the next decision). This guards against **training/serving skew**: a
silent bug where the model sees slightly different features in production.

**No power at night.** On the live forecast page the model showed about 0.1 kW at night.
LightGBM learns a *correction* to physics, and it left small positive values where
physics is zero. Serving now forces 0 when the clear-sky irradiance is 0. It's a rule
from physics, not a fitted value, so it's safe to apply.

**A forecast for any location needs a model without past power.** The Phase 3 model uses
power lags, which a new location doesn't have. I trained a no-lag variant the same way,
with the same 2025 test, and set a rule beforehand: serve it only if it beats physics.

- It does: RMSE 10.29% against 10.93% for physics.
- The API serves it, and falls back to physics if the file is missing. The response says
  which method was used.
- With lags the model scores 9.99%. So past power is worth only about 0.3 points; the
  forecast weather carries almost all the skill.

**`/expected` flags in-sample periods.** The served performance model was trained on all
the data, so for past dates its expectation is *in-sample*. During 1403's half-power
fault it gives a ratio of **0.68**, while the honest out-of-fold prediction used by the
alerts gives **0.50**. The model partly learned the fault. The response sets
`in_sample: true`, and the dashboard warns about it.

**Live weather is cached for 60 minutes, separately from the historical cache.** Past
weather never changes, so that cache never expires. A forecast is updated every few
hours. Mixing the two would either serve stale forecasts or re-download history. The
live calls retry twice at most, then answer 503 quickly rather than hang.

**Quote prices are sourced, and the uncertain ones can be overridden in the request.**

- STEG bands come from the official tariff page.
- Whether STEG prices *all* of a month's kWh at the band reached, or each band
  separately, isn't stated in any official document I found. Most recent sources say
  "all", so that's the default, with a config switch for the other.
- System price and PROSOL subsidy: the sources disagree, so I took middle and
  conservative values, and the request can override both.

**For a site outside the registry, the time zone comes from the longitude.** For example
10° E gives UTC+1. It's only used to group hours into local days. A time-zone library
would be exact, but it's another dependency for little gain; DST is ignored.

## Results

Response times on this laptop (TestClient, real files and network):

| Request | Time |
|---|---|
| `/health`, `/alerts` | 0.01–0.03 s |
| `/expected`, 31 days of hourly data for 2107 | 0.30 s |
| `/forecast`, new location (calls Open-Meteo) / same location again (cached) | 0.98 s / 0.07 s |
| `/cleaning`, new location | 0.80 s |
| `/estimate`, new location (5 years of archive weather) / again | 5.7 s / 0.27 s |

No-lag forecast model (2107, 2025 test, RMSE as % of capacity):

| Horizon | No-lag model | With lags (Phase 3) | Physics | Persistence |
|---|---|---|---|---|
| 1–6 h | 9.66 | — | 10.55 | — |
| 9–24 h | 10.47 | — | 10.93 | — |
| 30–48 h | 10.71 | — | 11.29 | — |
| **All** | **10.29** | 9.99 | 10.93 | 15.33 |

Example quote for a 3 kWp system in Tunis, 350 kWh/month, default prices:

- Production: 4,787 kWh a year (bad year 4,722), or 1,596 kWh/kWp.
- STEG bill: from 1,432 to 3 TND a year.
- Net price: 6,300 TND (9,000 TND minus 2,700 TND subsidy).
- Payback: **4.4 years**.
- The quote also flags 636 kWh a year of lost surplus, and suggests 2.6 kWp instead.

At this consumption the bill falls from the 341-millimes band to almost nothing, which
is why the payback is so short.

Live examples on 22 December 2026:

- **Tunis forecast:** 17 kWh tomorrow (cloudy), then 36 kWh, for 10 kWp.
- **Cleaning:** "wait for the rain" in Tunis, Tozeur and Bizerte, where 5–20 mm is
  forecast tomorrow. In Sfax and Gabès cleaning doesn't pay at winter output.

Tests: 116 pass, 19 of them new for the API, quote and no-lag model. None uses the
network: the tests replace the Open-Meteo calls with synthetic weather.

## Limitations and known issues

- **The forecast model is trained at one US site** (2107, 893 kW) and applied anywhere.
  The physics part transfers. The learned correction (scale 0.94 plus LightGBM) partly
  describes that plant and that climate. It was never tested in Tunisia, because there
  is no Tunisian production data.
- **No authentication, no rate limit.** Anyone who can reach the API can call
  Open-Meteo through it. This needs fixing before a public deployment (owner's phase).
- **Data and models are read from local files** (`Store`). Moving to MLflow or DVC means
  changing only `Store`.
- **The quote assumes** today's tariffs with no increase, monthly net metering with the
  surplus credit lost at year end, and the energy part of the bill only (fixed fees and
  taxes are left out). STEG's billing method is uncertain, as described above.
- **`/expected` for past dates is in-sample.** The honest numbers are the out-of-fold
  ones behind the alerts. A model retrained up to a cutoff date would fix this
  (owner's retraining phase).
- **For locations outside the registry, the time zone is approximate** (from the
  longitude, no DST), which only affects how hours are grouped into days.
- **The dashboard has few tests.** Its wording rules (`dashboard/labels.py`) are tested;
  the pages are a thin display layer, checked by hand in the browser.

## Addendum: a dashboard a client can read (2026-12-24)

The first dashboard was written for an engineer. It used words like "ratio",
"out-of-fold", "physics only" and `dead_inverter`, and it never put a number in dinars.
It was redesigned so it can be shown to a solar company, without losing anything:

- **Home page.** Four cards (Monitor, Clean, Forecast, Quote) and four headline numbers.
- **The menu is grouped by job:** Monitor (Fleet, Installation health, Problems),
  Maintain (Cleaning), Sell (Forecast, Quote).
- **Every page follows the same pattern:** the question it answers, then the answer in
  large numbers, then the chart, then a "How to read this page" box.
- **Plain words.** Each alert kind gets a client label, a meaning and a recommended
  action: "Inverter stopped", "Dirty panels" and so on (`labels.py`). The performance
  ratio becomes a **health score** with bands: ≥ 95 % healthy, 85–95 % watch,
  < 85 % needs attention. These bands are for display only; the detector doesn't use them.
- **Money.** `/alerts` now returns `lost_kwh` (loss per kWp × capacity) and `lost_tnd`
  (× the STEG tariff from `monitoring.yaml`). `/estimate` returns `yearly_saving_tnd`,
  one value per year of the system's life. The quote's money-balance chart uses exactly
  the numbers behind `lifetime_saving_tnd`; it doesn't recompute anything.
- **Technical view switch** in the sidebar. When it's off, a client sees no model terms.
  When it's on, the physics line, the model name, the in-sample warning and raw tables
  come back.
- **Honesty.** The measured sites are shown as **"Demo · …"** because they are public US
  systems, not the client's. "Data check" alerts (over-performance) are not counted as
  energy lost.
- **Theme** in `.streamlit/config.toml` (amber accent, navy sidebar, system fonts so it
  works offline) and an SVG logo.

Something to know before a demo: on the Cleaning page, "never clean" costs about the
same as the SolarOps rule. In this dry climate, dust losses at 10 kWp are small next to a
150 TND visit. The honest sales message is "SolarOps saves about 1,200 TND/year compared
with monthly cleaning, and tells you the few times a visit is worth it". It is not
"cleaning makes money".

## Interview questions

1. **How do you avoid training/serving skew?**
   - The API calls the same `build_features` function that training used.
   - A test compares the served `/expected` values with the training-path prediction,
     to three decimals.
   - The only serving-only step, zero at night, is explicit and also applied in the
     test.
2. **Why does `/forecast` use a different model than the one you evaluated first?**
   - The best model uses past power, which doesn't exist for a new location.
   - I trained a no-lag variant and decided *before* seeing the result to serve it only
     if it beat physics on the same 2025 test. It did: 10.29% against 10.93%.
   - The API says which method answered, and falls back to physics.
3. **What happens when Open-Meteo is down?**
   - Live calls have a 20 s timeout and at most 2 retries, then raise
     `WeatherUnavailable`. The API returns 503 with the reason.
   - A forecast fetched in the last 60 minutes is served from the cache.
   - The dashboard shows the error message instead of crashing.
4. **Why is the dashboard a separate client rather than importing the code?**
   - Separation: the API can serve other clients, such as a mobile app or a reporting
     job.
   - The two scale and deploy independently.
   - The API is the single tested contract. The cost is one HTTP hop per call.
5. **How do you test an API that depends on a live weather service?**
   - Dependency injection: the `Store` is swapped for a small one built from synthetic
     data with tiny real models.
   - `fetch_live` and `fetch_archive` are replaced with functions that return
     synthetic weather.
   - Tests can then check exact behaviour: 40 dry days at 0.45%/day gives 18% dust; rain
     in 3 days gives "wait"; an outage gives 503. No network involved.

## Try it yourself

1. In `configs/models.yaml`, change `serving.forecast_model` to a name that doesn't
   exist, restart the API, and open the Forecast page. What does the response's
   `method` say now? Compare the 48-hour totals with the model's. Then put the name
   back.
2. In `configs/estimate.yaml`, change `steg.billing` from `whole` to `progressive`,
   restart the API, and request a quote for 350 kWh/month in Tunis. Why does the payback
   get *longer*? Hint: compare the price of the last kWh a household pays under each
   method.
