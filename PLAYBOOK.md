# PLAYBOOK — building the SolarOps app with Claude Code

How to use it: in Claude Code, say **"Do Phase N of PLAYBOOK.md"**. Claude plans, waits for your OK, builds, writes a learning note, then stops.

## Rules for every phase (Claude Code)
1. Read CLAUDE.md and this phase, then show a short **plan** (files, functions, decisions). Wait for the owner's OK.
2. Build in small steps. Commit after each working step.
3. Add tests for the core logic (no network in tests).
4. Show the key results: numbers, tables, and plots saved to `docs/figures/` or a notebook.
5. Write `docs/learning/phase-N.md` with these sections:
   - **What was built**: modules and what each does, in plain words
   - **Key decisions and why**: alternatives considered and the trade-offs
   - **Results**: the metrics, and what they mean
   - **Limitations and known issues**
   - **Interview questions**: 5 likely questions with short answers
   - **Try it yourself**: 2 small changes the owner can make by hand to check their understanding
6. Stop. Don't start the next phase.

---

## Phase 1: Choose the systems (Day 1)
- Run `scripts/find_pvdaq_candidates.py` and read `data/interim/pvdaq_candidates.csv`.
- Look at the 2023 Solar Data Prize sites too (their `metadata/` and `data/` layout, size, period, sensors).
- For about 8 top candidates, download **one sample week** of production data. Pivot it to wide format and check:
  - the sampling interval
  - the units, including whether `power` really means kW
  - night values, gaps, clipping, and the timezone of `measured_on` vs `utc_measured_on`
- Pick **3–5 systems**. Good picks have a long history, fixed panels, AC power, and ideally POA irradiance and temperature, with at least one system showing soiling or dirt. Explain each choice.
- Fill `configs/sites.yaml` with the chosen systems (id, name, lat/lon, tilt, azimuth, capacity, timezone, data period, metric ids for AC power / POA / temperatures).
- Notebook `notebooks/01_explore_pvdaq.ipynb` with plots: a typical day, a cloudy day, one month, the whole history (daily energy).
- Write `docs/data_notes.md` covering the data quirks found.

## Phase 2: Ingestion and data quality (Days 2–3)
- `ingestion/pvdaq.py`: download one system for a date range (with caching and parallel downloads), pivot to wide, convert units, UTC index, resample to 15 min (or 1 h, explaining the choice), and save to `data/interim/`.
- `ingestion/openmeteo.py`: archive weather, historical forecasts (keep the forecast issue time), and air quality (dust, AOD) for any lat/lon. Include caching, retries, and respect for rate limits.
- `ingestion/simulate.py`: pvlib simulated production for the Tunisian sites, using Open-Meteo weather.
- `validation/schemas.py`: Pandera schemas for raw and clean data.
- A cleaning step: remove night hours, stuck values, outliers and clipping flags, and fill gaps under a limit. Report how much data was removed and why.
- Output `data/processed/<site>.parquet` (production + weather aligned on UTC).
- (Don't do DVC: the owner will.)

## Phase 3: Features and models (Days 4–6)
- `features/build.py`: solar position, clear-sky irradiance, POA transposition, cell temperature, clear-sky index, cyclic time features, and lag/rolling features. The same function is used for training and serving.
- `models/baseline.py`: physics-only pvlib model, persistence, and clear-sky baselines.
- `models/performance.py`: LightGBM on **observed** weather → expected power, with time-based cross-validation.
- `models/forecast.py`: LightGBM on **historical forecasts** → power at 1–48h horizons, and the skill score vs the baselines.
- Save models to `models/` as files, plus `metrics.json`. (Don't do MLflow: the owner will.)
- Notebook `02_models.ipynb`: results per site, error by hour and season, and plots of actual vs predicted.

## Phase 4: Monitoring logic (Days 7–8)
- `monitoring/faults.py`: inject simulated faults into clean data (dead inverter, partial drop, gradual soiling, shading at certain hours). Detect them from the gap between actual and expected output, classify the likely cause, and report precision, recall and detection delay.
- `monitoring/soiling.py`: estimate the soiling rate per site, with rain resetting it.
- `monitoring/cleaning.py`: cleaning cost (TND) vs lost energy × tariff, using the rain forecast → recommended cleaning date. Make the costs configurable in YAML.
- Notebook `03_monitoring.ipynb` with the evaluation.

## Phase 5: API and dashboard code (Days 10–11, without Docker)
- `api/`: FastAPI with endpoints `/forecast`, `/expected`, `/alerts`, `/cleaning`, `/estimate` (yield and savings for a quote), and `/health`. Use Pydantic schemas, load models from files, and add tests with TestClient.
- `dashboard/app.py`: Streamlit pages for a fleet overview/map, site detail (expected vs actual), alerts, cleaning plan, Tunisia forecast, and the savings estimator. The dashboard calls the API.
- Document the run commands in the README.
- (Don't do Docker, CI or the cloud: the owner will.)

---

## Then the owner builds (by hand, with help from Claude in chat)
MLflow tracking + registry → DVC → Prefect flows + replay simulator → Dockerfiles + compose → GitHub Actions CI → cloud deploy + CD → scheduled jobs → monitoring/drift (Evidently) → automated retraining → README and demo.
