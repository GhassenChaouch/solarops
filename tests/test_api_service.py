"""API: service endpoints (/health, /sites). TestClient, no network."""

from fastapi.testclient import TestClient


def test_health_lists_models_and_reports_missing_outputs(client: TestClient) -> None:
    body = client.get("/health").json()
    assert "pvdaq_1423_performance_weather" in body["models"]
    assert body["processed_sites"] == ["pvdaq_1423"]
    assert body["monitoring_outputs"]["alerts.csv"] is True
    # the test store has no cleaning outputs -> degraded, but still answering
    assert body["status"] == "degraded"


def test_sites_lists_the_registry(client: TestClient) -> None:
    sites = {s["id"]: s for s in client.get("/sites").json()}
    assert {"tunis", "pvdaq_1423", "dataprize_2107"} <= set(sites)
    assert sites["tunis"]["has_measured_data"] is False
    assert sites["pvdaq_1423"]["has_performance_model"] is True
    assert sites["pvdaq_4"]["has_performance_model"] is False  # not in the test store
