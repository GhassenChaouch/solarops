"""Home: what SolarOps does, in four cards, with the headline numbers."""

import streamlit as st

from solarops.dashboard.common import alerts_frame, real_losses, sites
from solarops.dashboard.labels import energy, money

FEATURES = [
    (
        "fleet",
        "Monitor every installation",
        "monitoring",
        "A model learns what each system should produce from the weather. When real "
        "production falls short, SolarOps raises an alert and names the likely cause.",
    ),
    (
        "cleaning",
        "Clean at the right time",
        "cleaning_services",
        "Estimates the dust on the panels, checks the rain forecast, and recommends a "
        "cleaning visit only when the energy recovered pays for it.",
    ),
    (
        "forecast",
        "Forecast the next 48 hours",
        "wb_sunny",
        "Hour-by-hour production for any location, from the latest weather forecast.",
    ),
    (
        "estimate",
        "Quote new customers",
        "request_quote",
        "Yearly production, STEG bill savings and payback for a new system, from five "
        "years of real local weather.",
    ),
]


def render(pages: dict[str, st.Page]) -> None:
    st.title("SolarOps")
    st.markdown(
        "#### Keep every solar installation producing, clean panels only when it pays, "
        "and win new customers with honest numbers."
    )

    table = sites()
    every = alerts_frame()
    alerts = real_losses(every)
    measured = int(table["has_measured_data"].sum())
    with st.container(horizontal=True):
        st.metric("Installations followed", len(table), border=True)
        st.metric("Problems detected", len(every), border=True)
        lost = float(alerts["lost_kwh"].fillna(0).sum()) if len(alerts) else 0.0
        value = float(alerts["lost_tnd"].fillna(0).sum()) if len(alerts) else 0.0
        st.metric("Energy loss found", energy(lost), border=True)
        st.metric("Value of that energy", money(value), border=True)

    st.subheader("What it does")
    for row in (FEATURES[:2], FEATURES[2:]):
        for col, (page, title, icon, text) in zip(st.columns(2), row, strict=True):
            with col, st.card(title, icon=f":material/{icon}:"):
                st.markdown(text)
                st.page_link(pages[page], label="Open", icon=":material/arrow_forward:")

    st.caption(
        f"{measured} demo installations use real, public measured data (NREL PVDAQ, USA); "
        f"the {len(table) - measured} Tunisian cities are simulated from local weather. "
        "Energy is valued at the STEG tariff."
    )
