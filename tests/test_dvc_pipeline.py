"""dvc.yaml must follow the configs: a site added in one place but not the other is caught."""

from typing import Any

import yaml

from solarops.config import REPO_ROOT, load_model_config, load_sites


def pipeline() -> dict[str, Any]:
    return yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))


def processed_sites(deps: list[str]) -> set[str]:
    prefix = "data/processed/"
    return {
        d.removeprefix(prefix).removesuffix(".parquet")
        for d in deps
        if d.startswith(prefix) and d.endswith(".parquet")
    }


def test_every_site_has_a_build_stage() -> None:
    sites = pipeline()["vars"][0]["sites"]
    assert sorted(sites) == sorted(load_sites())


def test_train_depends_on_exactly_the_trained_sites() -> None:
    cfg = load_model_config()
    trained = set(cfg["performance"]["sites"]) | set(cfg["forecast"]["sites"])
    assert processed_sites(pipeline()["stages"]["train"]["deps"]) == trained


def test_monitor_depends_on_every_site_and_the_models() -> None:
    deps = pipeline()["stages"]["monitor"]["deps"]
    assert processed_sites(deps) == set(load_sites())
    assert "models" in deps


def test_dependency_paths_exist() -> None:
    for name, stage in pipeline()["stages"].items():
        stage = stage.get("do", stage)
        for dep in stage["deps"]:
            if not dep.startswith(("data/", "models")):  # data is pulled with DVC
                assert (REPO_ROOT / dep).exists(), f"{name}: {dep}"
