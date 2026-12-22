"""Small client for the SolarOps API, used by the dashboard.

The dashboard never reads files or models itself: everything goes through the API, so
the two can run (and later be deployed) separately. Base URL from SOLAROPS_API_URL.
"""

import os
from typing import Any

import requests

DEFAULT_URL = "http://localhost:8000"


class ApiError(RuntimeError):
    """The API answered with an error, or could not be reached."""

    def __init__(self, status: int | None, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


def base_url() -> str:
    return os.environ.get("SOLAROPS_API_URL", DEFAULT_URL).rstrip("/")


def call(method: str, path: str, timeout: float = 60, **kwargs: Any) -> Any:
    """JSON of an API call; ApiError with the API's own message otherwise."""
    try:
        response = requests.request(method, f"{base_url()}{path}", timeout=timeout, **kwargs)
    except requests.RequestException as err:
        raise ApiError(None, f"API not reachable at {base_url()}: {err}") from err
    if response.status_code != 200:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise ApiError(response.status_code, str(detail))
    return response.json()


def get(path: str, **params: Any) -> Any:
    return call("GET", path, params={k: v for k, v in params.items() if v is not None})


def post(path: str, body: dict[str, Any]) -> Any:
    return call("POST", path, json=body, timeout=180)
