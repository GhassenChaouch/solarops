"""Smoke tests: check the package imports and the site config is readable."""

from pathlib import Path

import yaml

import solarops

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_package_imports() -> None:
    assert solarops is not None


def test_sites_config_has_tunisian_cities() -> None:
    sites = yaml.safe_load((CONFIG_DIR / "sites.yaml").read_text(encoding="utf-8"))
    ids = {site["id"] for site in sites["simulated_sites"]}
    assert ids == {"tunis", "sfax", "tozeur", "gabes", "bizerte"}
