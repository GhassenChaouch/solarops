"""Shared dashboard helpers: cached API calls, the technical-view switch, page headers.

Every number comes from the API (see client.py); this module only shapes and shows it.
"""

from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from solarops.dashboard.client import ApiError, get, post
from solarops.dashboard.labels import PROBLEMS, problem, site_label

# One color per meaning (categorical slots in a fixed order, as in the notebooks).
KIND_COLORS = {
    "dead_inverter": "#257de0",
    "partial_loss": "#f47230",
    "soiling": "#00b894",
    "shading": "#f2a600",
    "snow": "#ee7fac",
    "over_performance": "#008a17",
}
MEASURED, EXPECTED, PHYSICS = "#191919", "#257de0", "#999999"
SOLAR, CONSUMPTION = "#f2a600", "#257de0"
GOOD, WATCH, BAD = "#008a17", "#f2a600", "#d03b3b"
TECHNICAL_KEY = "technical_view"


# --- data from the API (cached so that page switches are instant) ----------------------


@st.cache_data(ttl=60, show_spinner=False)
def api_get(path: str, **params: Any) -> Any:
    return get(path, **params)


@st.cache_data(ttl=600, show_spinner=False)
def api_post(path: str, body_items: tuple) -> Any:
    return post(path, dict(body_items))


def safely(work, *args, **kwargs) -> Any | None:
    """Run an API call; show its error on the page instead of crashing."""
    try:
        return work(*args, **kwargs)
    except ApiError as err:
        st.error(err.detail, title=f"The API could not answer ({err.status or 'offline'})")
        return None


def sites() -> pd.DataFrame:
    """Registered sites, with the display name a client should see."""
    table = pd.DataFrame(api_get("/sites")).set_index("id")
    table["label"] = [site_label(r["name"], r["has_measured_data"]) for _, r in table.iterrows()]
    return table


def alerts_frame(**params: Any) -> pd.DataFrame:
    """/alerts with client wording added (problem name, recommended action)."""
    frame = pd.DataFrame(api_get("/alerts", **params))
    if frame.empty:
        return frame
    frame["problem"] = [problem(k).label for k in frame["kind"]]
    frame["action"] = [problem(k).action for k in frame["kind"]]
    frame["output_pct"] = (100 * frame["mean_ratio"]).round(0)
    for col in ("lost_kwh", "lost_tnd"):
        if col not in frame:
            frame[col] = None
    return frame


def real_losses(frame: pd.DataFrame) -> pd.DataFrame:
    """Alerts that lost energy (over-performance is a data problem, not a gain)."""
    return frame[frame["kind"] != "over_performance"] if len(frame) else frame


def problem_scale() -> alt.Scale:
    return alt.Scale(
        domain=[PROBLEMS[k].label for k in KIND_COLORS], range=list(KIND_COLORS.values())
    )


def local(times: pd.Series, tz: str) -> pd.Series:
    """UTC ISO strings -> naive local times, for display."""
    return pd.to_datetime(times, utc=True).dt.tz_convert(tz).dt.tz_localize(None)


# --- page furniture ----------------------------------------------------------------------


def technical() -> bool:
    """True when the sidebar 'Technical view' switch is on (model details shown)."""
    return bool(st.session_state.get(TECHNICAL_KEY, False))


def header(title: str, question: str, icon: str) -> None:
    """Page title plus the one question the page answers."""
    st.title(title, icon=f":material/{icon}:")
    st.markdown(f"#### {question}")


def how_to_read(*lines: str) -> None:
    with st.expander("How to read this page", icon=":material/help:"):
        for line in lines:
            st.markdown(f"- {line}")


def technical_details(label: str = "Technical details"):
    """A folded section, opened by default in the technical view."""
    return st.expander(label, icon=":material/code:", expanded=technical())
