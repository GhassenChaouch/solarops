"""Shared fixtures for the API tests."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from api_fixtures import build_store
from solarops.api.main import app, get_store
from solarops.api.store import Store


@pytest.fixture(scope="session")
def api_store(tmp_path_factory: pytest.TempPathFactory) -> Store:
    return build_store(tmp_path_factory.mktemp("store"))


@pytest.fixture
def client(api_store: Store) -> Iterator[TestClient]:
    app.dependency_overrides[get_store] = lambda: api_store
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
