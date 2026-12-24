# Phase 10: CI/CD with GitHub Actions

Every push and pull request is checked on GitHub's servers: code style, the whole test
suite, and a Docker image that must really start. Every push to `main` publishes that
tested image, ready for the cloud step to deploy.

## What was built

| File | What it does |
|---|---|
| `.github/workflows/ci.yml` | Three jobs: `lint`, `test`, then `docker` (build, smoke test, publish). |
| `.github/dependabot.yml` | Weekly update pull requests for the Python libraries (uv), the GitHub Actions and the Docker base image. |
| `README.md` | CI badge and a CI/CD section. |

```
push / pull request ──► lint ──┐
                        test ──┴──► docker: build ─► compose up ─► health checks ─► (main) push to ghcr.io
```

## Key decisions and why

- **Lint and test in parallel, Docker after both.** The fast checks fail early and
  cheaply. The image is only built for code that already passed them.
- **pre-commit is the lint job.** The same hooks as the repo's
  `.pre-commit-config.yaml`, so there's one list of rules. It never ran on the laptop
  (Smart App Control blocks it), so CI is where it is enforced. Before the first push
  it was run over every file in a container, and nothing needed fixing.
- **`uv sync --frozen`.** CI installs exactly the versions in `uv.lock`, the same ones
  the laptop and the image use. A lock file that is out of date fails instead of
  quietly resolving something new.
- **The tests need nothing from outside.** No data, no DVC, no secrets, no network:
  they use small synthetic data. This rule was set in Phase 1, and it's why CI is
  simple.
- **Smoke test with no data.** CI has no models or data, so the check is "the API
  starts, answers `/health` (status `degraded`), and the dashboard answers its health
  endpoint", all through `docker compose up --wait`. It proves the image, the compose
  file and the health checks work together, not the models.
- **Publish the image that was tested.** On `main` the job pushes the very image the
  smoke test ran (`load: true`, then `docker push`), not a second build.
- **Two tags.** `latest` moves with `main`. The short commit SHA never moves, so a
  deployment can name an exact version and roll back to an older one.
- **No secrets to manage.** The job logs in to ghcr.io with the `GITHUB_TOKEN`
  GitHub gives each run. Only the `docker` job gets `packages: write`; the
  others can only read the code.
- **Layer cache in GitHub's cache.** `cache-from/to: type=gha` reuses the 1.26 GB
  libraries layer between runs when `uv.lock` has not changed.
- **A newer push cancels the older run** on the same branch (`concurrency`).
- **Dependabot + CI.** Each update pull request runs the full pipeline, so a breaking
  update (like the `whenever` one found in the Docker step) shows up as a red check
  instead of on the next deployment. Small updates are grouped into one pull request.

## Results

First run, on the push of the CI commits (cold caches): **green, 5 min 7 s**.

| Job | Result | Time |
|---|---|---|
| `lint` | passed | 16 s |
| `test` | passed (150 tests) | 70 s |
| `docker` | built, smoke test passed, published | 3 min 42 s |

- Published: `ghcr.io/ghassenchaouch/solarops:latest` and `:sha-<commit>`. The repo is
  public, so the image can be pulled without logging in.
- Checked before the first push, so the first run would be green: pre-commit over all
  files (in a container: nothing to fix), `actionlint` on the workflow (no findings),
  and the smoke test with empty `data/` and `models/` (healthy in 18 s).
- Dependabot opened **3 pull requests** within minutes, and CI passed on each:
  the GitHub Actions group (8 updates), a boto3 patch, and `uv_build` 0.14. One of
  Dependabot's own update jobs (uv) reported a failure; it still opened its pull
  requests. Nothing is merged automatically: each one waits for a review.

## Limitations and known issues

- **No deployment yet.** "CD" here means continuous *delivery*: a versioned image
  is ready after every green push to `main`. Running it on a server is the cloud step.
- **The smoke test does not check the models.** CI has no data (DVC storage is a
  folder on the laptop), so model quality is checked by the tests' synthetic
  data, not by real metrics. With cloud DVC storage, CI could pull the data and fail
  if a metric got worse.
- **No image vulnerability scan** (for example Trivy) and no test coverage
  report yet.
- **`main` is not protected by itself.** A direct push still lands even if CI fails;
  branch protection (GitHub settings) makes a green CI required before merging.

## Interview questions

1. **What is the difference between CI, continuous delivery and continuous deployment?**
   CI checks every change automatically (lint, tests, build). Continuous delivery also
   produces a release that is ready to deploy (here: an image in a registry).
   Continuous deployment ships it to production automatically too. This project does
   the first two; the cloud step adds the third.

2. **Why run the smoke test with no data?**
   It tests what CI can test: that the image builds, the services start, find each
   other and report healthy. Data and models live in DVC, not in git, and the API is
   designed to start degraded rather than crash when they are missing.

3. **Why tag images with the commit SHA as well as `latest`?**
   `latest` changes on every push, so it can't say what is running. A SHA tag points
   at one exact build, which makes a deployment repeatable and a rollback one command.

4. **How does CI get permission to push the image without a secret?**
   Each run gets a short-lived `GITHUB_TOKEN`. The workflow grants it `packages: write`
   only in the job that publishes, following least privilege.

5. **Why `uv sync --frozen` in CI?**
   It makes CI fail if `uv.lock` doesn't match `pyproject.toml`, and it installs the
   exact versions that were tested locally and that go into the image.

6. **What does Dependabot add?**
   Regular, small update pull requests, each one tested by CI. Libraries stay current
   in small steps instead of one risky jump, and breaking changes show up as a red
   check.

## Try it yourself

- Open **Actions** on the GitHub repo: each push shows the three jobs, their logs, the
  `pytest-report` artifact, and the list of published tags in the run summary.
- Open **Packages** on your GitHub profile for the published image, then:

```powershell
docker pull ghcr.io/ghassenchaouch/solarops:latest
```

- Break a test on a branch, open a pull request, and watch CI turn red; the image is
  not published.
