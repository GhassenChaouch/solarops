"""MLflow model registry: register new models and decide which version is served (Phase 6).

Registered models (configs/models.yaml 'registry'):
    solarops-forecast              the forecast model the API's /forecast serves
    solarops-performance-<site>    each site's performance model (sensor feature set)

Every training session adds a new version of each. The version the API should serve
carries the alias "champion". A new version takes the alias only if it passes
`should_promote`: it must beat the physics baseline AND have a lower test RMSE than the
current champion. Otherwise it stays registered, without the alias, and the reason is
saved as a tag on the version ("promotion") so it shows in the MLflow UI.

Aliases replaced MLflow's old fixed stages (Staging/Production), which are deprecated.
"""

from typing import Any

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from solarops.config import load_model_config


def registered_names(model_names: list[str]) -> dict[str, str]:
    """Map the model files to register -> their registered model name."""
    cfg = load_model_config()["registry"]
    wanted = {file: registered for registered, file in cfg["models"].items()}
    suffix = f"_performance_{cfg['performance_feature_set']}"
    for name in model_names:
        if name.endswith(suffix):
            wanted[name] = f"solarops-performance-{name.removesuffix(suffix)}"
    return {name: wanted[name] for name in model_names if name in wanted}


def should_promote(
    candidate: dict[str, float],
    champion: dict[str, float] | None,
    metric: str | None = None,
    min_skill: float | None = None,
) -> tuple[bool, str]:
    """The promotion rule. Returns (promote?, reason in plain words).

    `candidate` and `champion` are the metrics of their training runs.
    """
    cfg = load_model_config()["registry"]["promotion"]
    metric = metric or cfg["metric"]
    min_skill = cfg["min_skill_vs_physics"] if min_skill is None else min_skill
    skill = candidate.get("skill_vs_physics")
    if skill is None or skill <= min_skill:
        return False, f"skill vs physics {skill} is not above {min_skill}"
    if champion is None or metric not in champion:
        return True, "first version with a score: becomes champion"
    new, old = candidate[metric], champion[metric]
    if new < old:
        return True, f"{metric} {new:.3f} beats champion {old:.3f}"
    return False, f"{metric} {new:.3f} does not beat champion {old:.3f}"


def champion_metrics(client: MlflowClient, registered: str, alias: str) -> dict | None:
    """Metrics of the training run of the current champion, or None if there is none."""
    try:
        version = client.get_model_version_by_alias(registered, alias)
    except MlflowException:
        return None
    if not version.run_id:
        return None
    return dict(client.get_run(version.run_id).data.metrics)


def register_and_promote(
    logged: dict[str, dict[str, str]], client: MlflowClient | None = None
) -> dict[str, dict[str, Any]]:
    """Register the logged models that are configured, then apply the promotion rule.

    `logged` maps model file name -> {"run_id", "model_uri"} (from tracking.log_models).
    Returns per registered model: version, promoted, reason.
    """
    client = client or MlflowClient()
    alias = load_model_config()["registry"]["alias"]
    results: dict[str, dict[str, Any]] = {}
    for name, registered in registered_names(list(logged)).items():
        run_id, model_uri = logged[name]["run_id"], logged[name]["model_uri"]
        champion = champion_metrics(client, registered, alias)  # before the new version
        model_version = mlflow.register_model(model_uri, registered, tags={"model_file": name})
        version = str(model_version.version)
        candidate = dict(client.get_run(run_id).data.metrics)
        promote, reason = should_promote(candidate, champion)
        if promote:
            client.set_registered_model_alias(registered, alias, version)
        client.set_model_version_tag(registered, version, "promotion", reason)
        results[registered] = {"version": version, "promoted": promote, "reason": reason}
        print(f"{registered} v{version}: {reason}", flush=True)
    return results


def champion_uri(registered: str) -> str:
    """URI that loads the version to serve, e.g. models:/solarops-forecast@champion."""
    return f"models:/{registered}@{load_model_config()['registry']['alias']}"
