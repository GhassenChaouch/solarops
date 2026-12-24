# Phase 9: Docker

One command starts SolarOps on any machine with Docker: no Python, no uv, no setup.

```powershell
docker compose up --build
```

## What was built

| File | What it does |
|---|---|
| `docker/Dockerfile` | One image for every service, built in two stages: uv installs the locked libraries, then the runtime stage copies only the virtualenv and the code. Non-root user, health check. |
| `.dockerignore` | Keeps data, models, `.git`, `.venv`, notebooks and tests out of the build. |
| `docker-compose.yml` | One service per process, all from the same image. See the table below. |
| `scripts/serve_flows.py` | New options `--no-training` and `--no-track` for the container worker. |
| `src/solarops/pipelines/flows.py` | `deployments()`: the served flows and their schedules, now testable. |
| `.env.example` | `SOLAROPS_API_URL` and the four host ports. |
| `tests/test_replay.py` | 2 tests: the served deployments, and that Prefect can compute the schedule dates. |

| Service | Port | Starts with | Command |
|---|---|---|---|
| `api` | 8000 | always | `uvicorn solarops.api.main:app` |
| `dashboard` | 8501 | always | `streamlit run src/solarops/dashboard/app.py` |
| `prefect-server` | 4200 | `--profile pipelines` | `prefect server start` |
| `worker` | — | `--profile pipelines` | `python scripts/serve_flows.py --no-training --no-track` |
| `mlflow` | 5000 | `--profile mlflow` | `mlflow ui` on the host's `mlflow.db` |

## Key decisions and why

- **One image, many services.** The API, dashboard, worker and both UIs need the same
  code and nearly the same libraries. One image means one build, one thing to scan
  and version, and every service runs the exact same code. The cost: the dashboard
  carries LightGBM and MLflow it never uses (image 1.83 GB). Per-service images
  are a later optimisation, if pull time ever matters.
- **Two build stages.** uv and the build cache stay in the first stage. The runtime
  image gets only the virtualenv and the code.
- **Libraries before code.** `pyproject.toml` and `uv.lock` are copied first and
  installed in their own layer. A code change rebuilds only the small layers on top:
  the libraries are 1.26 GB, our code about 0.5 MB.
- **`uv sync --frozen`.** The image gets exactly the versions in `uv.lock`, the same
  ones the tests ran on. It fails instead of quietly resolving new versions.
- **Data is mounted, not copied.** `data/` (about 200 MB) and `models/` come from the
  host folder. The image holds code only, DVC stays in charge of the data, and a new
  model or a new replay day needs no rebuild. On a new machine: `dvc pull` first. In
  the cloud step the data will come from DVC storage the same way.
- **Read-only where possible.** `models/` is read-only for every service. `data/` is
  writable for the API (the weather cache grows with new forecasts) and the worker
  (it writes the replay day).
- **Profiles.** Plain `docker compose up` is the client demo: API and dashboard. The
  engineering tools start only when asked: `--profile pipelines`, `--profile mlflow`.
- **Health checks and start order.** The dashboard waits until the API answers
  `/health`, and the worker waits for the Prefect server. Everything is healthy
  about 20 s after `up`.
- **Services find each other by name.** On the compose network the dashboard calls
  `http://api:8000` and the worker calls `http://prefect-server:4200/api`. These
  settings come from environment variables, so the code did not change.
- **Training stays on the host.** The monthly training runs `dvc repro` and `dvc push`,
  which need the git checkout and the DVC remote, and it writes to the MLflow store on
  the host. The container worker runs the daily operational flows; training becomes
  a separate job in the CI/CD and cloud steps.
- **Non-root user.** The processes run as `solarops` (uid 1000). The folders they write
  to are created and owned by that user in the image.

## Results

- **Build:** 6.8 min the first time (it downloads the libraries); about 4 min after a
  dependency change; seconds after a code-only change. Image: 1.83 GB.
- **Start:** `docker compose up`: API and dashboard healthy in **20 s**.
- **Checked in containers:**
  - the API: 12 models, the full replay (day 365, 26 alerts, 4/4 test faults
    caught), 226 batch alerts, and a live 48 h Tunis forecast from Open-Meteo;
  - every dashboard page, including Live monitoring;
  - the Prefect server and worker: a replay restart (23 s) and 5 replay days (15 s)
    ran as real deployments; the scheduler queued the next daily runs at 05:00 UTC
    (06:00 in Tunis);
  - the MLflow UI: 6 registered models with their `champion` alias, 3 experiments.
- **Running in Docker found 3 real bugs** that the tests had missed:
  1. `serve_flows.py` passed `timezone=` to `to_deployment`, which Prefect 3.9
     rejects, so the schedules had never started. Fix: `schedule=Cron(..., timezone=)`,
     moved into `flows.deployments()` with a test.
  2. With `whenever` 0.10.5 on Python 3.12, Prefect's scheduler failed on **every**
     cron schedule ("tzinfo must be of type ZoneInfo"). Reproduced in a clean
     container and fixed by `whenever` 0.11.1. A regression test now asks the Prefect
     server code for the next dates.
  3. The Prefect UI could not unpack its files into the read-only package folder
     (non-root user). Fix: `PREFECT_UI_STATIC_DIRECTORY` on the Prefect volume.
- 150 tests pass. They don't need Docker.

## Limitations and known issues

- **Image size.** 1.83 GB, mostly the libraries (MLflow, Prefect, LightGBM, Streamlit,
  pyarrow). Fine on a laptop. In the cloud it slows the first pull.
- **MLflow artifacts made on Windows.** Runs logged on the laptop store their files
  under a `file:///C:/...` path. The MLflow UI in the container shows their runs,
  metrics and registry, but can't open those files.
- **The worker uses the host's folder.** It writes the replay into `./data/live`.
  Running the worker in Docker and the replay scripts on the host at the same time
  would mix two writers.
- **The Prefect UI shows a "V1 UI will be removed in 3.10" banner.** It is Prefect's own
  notice and doesn't affect anything.
- **Not done here:** pushing the image to a registry, scanning it for vulnerabilities, and
  running it in the cloud. Those belong to the CI/CD and deployment steps.

## Interview questions

1. **Why one image for five services?**
   They share code and libraries. One build gives one version of the truth, and each
   service only differs by its command. The trade-off is size. Separate images are
   worth it when pull time or attack surface matters more than simplicity.

2. **Why copy `uv.lock` and install before copying the code?**
   Docker caches layers in order. Libraries change rarely, code often. Installing the
   libraries first means a code change reuses the 1.26 GB layer and rebuilds in seconds.

3. **Why not put the data and models in the image?**
   The image would grow by about 200 MB and need a rebuild for each new model or
   replay day. Mounting keeps the image as code only, and DVC stays the one place that
   versions the data.

4. **How does the dashboard find the API inside compose?**
   Compose puts the services on one network where each one's name is a host name.
   `SOLAROPS_API_URL=http://api:8000` is set in the compose file; the code reads it
   from the environment and doesn't change.

5. **What did containerising catch that the tests did not?**
   Three bugs in the scheduling path, which no test had exercised: a wrong Prefect
   argument, a library version mismatch that broke every cron schedule, and a
   permission problem from running as non-root. Each now has a fix, and the first
   two have tests.

6. **Why does training not run in the container?**
   It needs the git checkout and the DVC remote (to version its outputs) and writes to
   the MLflow store. In production it would be its own job with those credentials. The
   long-running worker only needs the daily flows.

## Try it yourself

Start Docker Desktop first. From the repo root:

```powershell
docker compose up --build
```

Open http://localhost:8501 (dashboard) and http://localhost:8000/docs (API). Then:

```powershell
docker compose --profile pipelines up -d
```

Open http://localhost:4200 → **Deployments**. Run **restart** and then
**fast-forward**, and watch the Live page change. Note: this replaces your replay in
`data/live`.

```powershell
docker compose --profile mlflow up -d mlflow
```

Open http://localhost:5000 for the registry. Stop everything:

```powershell
docker compose --profile pipelines --profile mlflow down
```
