# Phase 7: DVC, data and pipeline versioning

MLflow (Phase 6) records what a training run produced. It cannot bring back the data the
run was trained on: `data/` (2.4 GB) and `models/` are too big for git and were simply
ignored. The build steps were three scripts run by hand, in the right order, and after a
code change nobody knew which of them had to run again. DVC fixes both.

## What was built

| File | What it does |
|---|---|
| `data/raw/pvdaq/{pvdata,data_prize,metadata}.dvc`, `data/cache/openmeteo.dvc` | **Pointer files** for the external data snapshots: a hash, a size, a file count. Committed to git; the data itself goes to DVC storage. |
| `dvc.yaml` | **The pipeline**: 12 stages, each with its command, inputs (`deps`), settings (`params`) and outputs (`outs`). |
| `dvc.lock` | Written by DVC after each run: the exact hash of every input and output. Committed to git. |
| `.dvc/config` | DVC settings and the **remote**, where the data is pushed (a local folder for now). |
| `tests/test_dvc_pipeline.py` | Checks that `dvc.yaml` follows the configs (every site has a build stage, training depends on exactly the trained sites). |

**The pipeline** (`uv run python -m dvc dag` draws it):

```
 pvdata.dvc  data_prize.dvc  metadata.dvc  openmeteo.dvc      external snapshots
        \          |            |           /
         build@<site>   x 10 (tunis, sfax, ..., pvdaq_4, dataprize_2107)
              |                         \
            train  (5 measured sites)    \
              |                           \
            monitor  (all 10 sites + models)
```

| Stage | Command | Produces |
|---|---|---|
| `build@<site>` | `scripts/build_processed.py <site>` | `data/processed/<site>.parquet` + quality JSON |
| `train` | `scripts/train_models.py` (also logs to MLflow) | `models/` (and `models/metrics.json`, read by `dvc metrics`) |
| `monitor` | `scripts/run_monitoring.py` | `data/processed/monitoring/` (alerts, soiling, cleaning) |

## How it works, in four commands

```powershell
uv run python -m dvc repro          # run what is out of date, in order
uv run python -m dvc push           # upload data and outputs to the remote
uv run python -m dvc pull           # on another machine: download them
uv run python -m dvc metrics diff   # scores now vs the last commit
```

`dvc repro` compares the hashes in `dvc.lock` with the files on disk. A stage reruns
only if one of its inputs changed: edit `src/solarops/models/lgbm.py` and only `train`
and `monitor` rerun; change Tunis in `configs/sites.yaml`... all builds rerun, because
every build depends on the whole file (see Limitations).

## Key decisions and why

**Snapshot the external sources, not the intermediate files.** The PVDAQ bucket and the
Open-Meteo API are outside our control: files can be fixed, re-processed or removed, and
the weather APIs can return revised numbers. Those are snapshotted with `dvc add`.
Everything after them is produced by the pipeline, so it is tracked as stage outputs,
not added by hand. `data/interim/` (a cache rebuilt from raw) and
`data/raw/pvdaq/samples/` (Phase 1 exploration) are not tracked.

**Weather cache as a snapshot = an offline, repeatable build.** The build reads weather
from `data/cache/openmeteo/` and only calls the API for what is missing. With the
snapshot pulled, a rebuild needs no network and gets the same numbers.

**One build stage per site (`foreach`).** Ten stages from one template. A new site's
data rebuilds that site, not all ten, and the stages can be run one by one
(`dvc repro build@tunis`).

**`params` on the train stage.** The train stage depends on the `lightgbm`,
`performance` and `forecast` sections of `configs/models.yaml`, not the whole file. So
changing the MLflow or registry settings does not retrain anything, but changing the
learning rate does. `dvc params diff` shows what changed.

**DVC decides what to run, MLflow records what came out.** The train stage still logs
to MLflow. The two are linked by git: an MLflow run stores the git commit; that commit's
`dvc.lock` stores the hash of every input. `git checkout <commit>` then
`dvc checkout` restores the exact data and models of that run.

**The `.gitignore` trick.** git cannot see a file inside an ignored folder. `data/` is
now ignored as `/data/**` with exceptions for folders, `*.dvc` and `.gitignore` files,
so the pointer files can be committed while the data stays out of git.

**A local folder as the remote, for now.** The plan was DagsHub (free DVC storage next
to the GitHub repo), but it was closed to new accounts in December 2026. The remote is
`C:/Users/ASUS/dvc-storage`, outside the project. It is a real DVC remote, a second
copy of the data, so `dvc push`/`dvc pull` work and the switch to a cloud bucket is
one command:

```powershell
uv run python -m dvc remote add -d -f cloud gs://<bucket>/solarops   # or s3://...
uv run python -m dvc push
```

The cloud is chosen at the deploy step on purpose: the data should live in the same
cloud as the deployed app (a Cloud Storage bucket for Cloud Run, for example), so it
is moved once. Credentials for a cloud remote go in `.dvc/config.local` (set with
`--local`), which DVC gitignores, so they are never committed. Until then, CI and other
machines cannot `dvc pull`.

**`autostage`.** DVC stages its own pointer and lock files with `git add`
automatically, so they are not forgotten in a commit.

## Results

**Snapshot** (`dvc add`, 40 seconds): 11,348 PVDAQ files (1.97 GB), 16 Data Prize
files (45 MB), 167 metadata files, and the Open-Meteo cache (6 files, 118 MB). DVC's
local cache: 2.1 GB.

**Full rebuild from the snapshots** (`dvc repro` with no `dvc.lock` yet, so all 12
stages ran): **5.1 minutes**, offline.

| Check | Result |
|---|---|
| `models/metrics.json` vs the one from Phase 3 | identical, every score |
| Alerts (`monitoring/alerts.csv`) | identical, 226 rows |
| `dvc status` afterwards | "Data and pipelines are up to date." |
| MLflow registry | 6 new versions (v2), none promoted: each tied its champion, and a tie is not a win |

The processed parquet files are not byte-for-byte identical to the old ones (written by
an earlier version of the code), but everything computed from them is, which is the
check that matters.

The rebuild also tested Phase 6 for real: the train stage logged a second MLflow
session, and the promotion rule kept every champion, as designed.

## Limitations and known issues

- **Coarse dependencies.** Every build stage depends on all of `configs/sites.yaml`,
  `configs/settings.yaml` and every raw folder, because DVC tracks whole files and
  folders. Editing one site in `sites.yaml` therefore rebuilds all ten. Splitting the
  config per site would fix it; not worth it at ten sites.
- **Side effects outside DVC.** The train stage also writes to MLflow (`mlflow.db`,
  `mlartifacts/`), and the build stage rewrites `data/interim/`. DVC does not track
  those.
- **The snapshot is not refreshed automatically.** New PVDAQ months or new weather mean
  running the download scripts, then `dvc add` again, then `dvc repro`. Automating that
  is the job of the Prefect flows and scheduled jobs.
- **Disk.** DVC keeps a copy of every tracked file in `.dvc/cache` (about 2.2 GB here).
  Hard links would avoid the copy, but they let an edited file corrupt the cache.
- **The remote is on the same laptop.** It protects against deleting `data/` or the
  DVC cache, not against losing the disk, and nobody else can `dvc pull`. Moving it to
  a cloud bucket is part of the deploy step.
- **The first push to a cloud remote will be slow** (2.3 GB over a home connection).
  Later pushes only send the files whose hash changed.

## Interview questions

1. **Why not just put the data in git (or Git LFS)?**
   Git keeps every version of every file forever in every clone, which does not scale
   to gigabytes. DVC keeps only small hash files in git and the data in separate
   storage, pulled on demand. It also adds the pipeline, which LFS does not have.

2. **What does `dvc repro` do that a Makefile does not?**
   A Makefile compares file dates; DVC compares content hashes, including folders and
   chosen YAML parameters, and records them in `dvc.lock`. Touching a file without
   changing it reruns nothing, and the lock file is the proof of what produced what.

3. **How do you reproduce a model from six months ago?**
   The MLflow run gives the git commit. `git checkout` that commit, `dvc pull` (or
   `dvc checkout`) restores the data, models and outputs listed in its `dvc.lock`.
   `dvc repro` on that commit should then rerun nothing.

4. **What is in git and what is in DVC storage?**
   Git: code, configs, `dvc.yaml`, `dvc.lock`, the `*.dvc` pointer files. DVC storage:
   the raw downloads, the weather snapshot, processed data, models and monitoring
   results. Secrets (a cloud remote's keys, later) are in neither: `.dvc/config.local`.

5. **Why snapshot an API's responses?**
   APIs revise data and can disappear or rate-limit. Without the snapshot, the same
   code could produce a different dataset next month and the scores would not be
   comparable. With it, the build is offline and repeatable.

## Try it yourself

```powershell
uv run python -m dvc status          # what is out of date (nothing, after a repro)
uv run python -m dvc dag             # the pipeline
uv run python -m dvc metrics show    # model scores from models/metrics.json
```

Then change one model setting, for example `learning_rate: 0.03` to `0.05` in
`configs/models.yaml`, and run `dvc status` (only `train` and `monitor` are out of
date), `dvc repro`, and `dvc metrics diff` to see the scores move. Set it back with
`git checkout configs/models.yaml dvc.lock`, then `dvc checkout` (the old models
come back from the DVC cache, no retraining).
