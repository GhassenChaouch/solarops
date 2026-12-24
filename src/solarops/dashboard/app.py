"""SolarOps dashboard (Streamlit). Every number comes from the API.

Run (API first, from the repo root, two terminals):
    uv run python -m uvicorn solarops.api.main:app
    uv run python -m streamlit run src/solarops/dashboard/app.py

Written for a client presentation: plain words, one question per page, money in TND.
The sidebar "Technical view" switch brings back the model details (physics baseline,
ratios, raw tables) for an engineering audience. Times are shown in each site's local
time; the API speaks UTC. Theme: .streamlit/config.toml.
"""

from pathlib import Path

import streamlit as st

from solarops.dashboard.client import ApiError, base_url, get
from solarops.dashboard.common import TECHNICAL_KEY
from solarops.dashboard.views import home, live, maintain, monitor, sell

LOGO = Path(__file__).parent / "assets" / "logo.svg"


def sidebar() -> None:
    try:
        health = get("/health")
    except ApiError as err:
        st.error(err.detail, title=f"The SolarOps API is not running at {base_url()}")
        st.stop()
    st.sidebar.toggle(
        "Technical view",
        key=TECHNICAL_KEY,
        help="Show model details: physics baseline, ratios and raw tables",
    )
    if st.session_state.get(TECHNICAL_KEY):
        st.sidebar.caption(
            f"API {health['status']} at {base_url()} · {len(health['models'])} models"
        )


def main() -> None:
    st.set_page_config(page_title="SolarOps", page_icon=":material/solar_power:", layout="wide")
    st.logo(str(LOGO), size="large")
    pages = {
        "live": st.Page(
            live.live_page, title="Live monitoring", icon=":material/sensors:", url_path="live"
        ),
        "fleet": st.Page(
            monitor.fleet_page, title="Fleet overview", icon=":material/map:", url_path="fleet"
        ),
        "site": st.Page(
            monitor.site_page,
            title="Installation health",
            icon=":material/monitor_heart:",
            url_path="site",
        ),
        "alerts": st.Page(
            monitor.alerts_page,
            title="Problems detected",
            icon=":material/notifications:",
            url_path="alerts",
        ),
        "cleaning": st.Page(
            maintain.cleaning_page,
            title="Cleaning plan",
            icon=":material/cleaning_services:",
            url_path="cleaning",
        ),
        "forecast": st.Page(
            sell.forecast_page,
            title="48-hour forecast",
            icon=":material/wb_sunny:",
            url_path="forecast",
        ),
        "estimate": st.Page(
            sell.estimator_page,
            title="Customer quote",
            icon=":material/request_quote:",
            url_path="estimate",
        ),
    }

    def home_page() -> None:
        home.render(pages)

    start = st.Page(home_page, title="Home", icon=":material/home:", url_path="home", default=True)
    navigation = st.navigation(
        {
            "": [start],
            "Monitor": [pages["live"], pages["fleet"], pages["site"], pages["alerts"]],
            "Maintain": [pages["cleaning"]],
            "Sell": [pages["forecast"], pages["estimate"]],
        }
    )
    sidebar()
    navigation.run()


main()
