"""Maintain page: when to send a cleaning team."""

import altair as alt
import pandas as pd
import streamlit as st

from solarops.dashboard.common import (
    api_get,
    header,
    how_to_read,
    safely,
    sites,
    technical_details,
)
from solarops.dashboard.labels import CLEANING_ACTIONS, money

STRATEGIES = [  # backtest names -> client wording, in display order
    ("never clean", "Never clean", "#666666"),
    ("every 30 days", "Clean every month", "#f47230"),
    ("every 90 days", "Clean every 3 months", "#f2a600"),
    ("rule, no forecast", "SolarOps, without forecast", "#84b9f3"),
    ("rule + 7-day rain forecast", "SolarOps with rain forecast", "#257de0"),
]
SMART, MONTHLY = "rule + 7-day rain forecast", "every 30 days"


def cleaning_page() -> None:
    header(
        "Cleaning plan",
        "Should we send a cleaning team now, or let the rain do it?",
        "cleaning_services",
    )
    table = sites()
    simulated = table[~table["has_measured_data"]]
    results: dict[str, dict] = {}
    with st.spinner("Reading the last 3 months of rain and the 7-day forecast..."):
        for site_id in simulated.index:
            advice = safely(api_get, "/cleaning", site_id=site_id)
            if advice is not None:
                results[site_id] = advice
    if not results:
        return

    to_clean = [s for s, a in results.items() if a["action"] == "clean_now"]
    backtest = pd.DataFrame(
        [
            {"site": table.loc[s, "label"], **r}
            for s, a in results.items()
            for r in a["backtest"] or []
        ]
    )
    with st.container(horizontal=True):
        st.metric("Sites to clean now", f"{len(to_clean)} of {len(results)}", border=True)
        if len(backtest):
            yearly = backtest.pivot_table("total_tnd_per_year", "site", "strategy")
            saving = (yearly[MONTHLY] - yearly[SMART]).mean()
            st.metric(
                "Saved per year vs monthly cleaning",
                money(saving),
                border=True,
                help="Average over the Tunisian cities, for a 10 kWp system, 2017-2025 weather",
            )
            st.metric(
                "Visits per year (SolarOps)",
                f"{backtest[backtest['strategy'] == SMART]['cleanings_per_year'].mean():.1f}",
                border=True,
                help="Instead of 12 with monthly cleaning",
            )

    st.subheader("Today's advice")
    cols = st.columns(3)
    for n, (site_id, advice) in enumerate(results.items()):
        label, icon, color = CLEANING_ACTIONS[advice["action"]]
        rain = sum(d["mm"] for d in advice["rain_next_days"])
        with cols[n % 3], st.card(table.loc[site_id, "label"], icon=":material/location_on:"):
            st.badge(label, icon=f":material/{icon}:", color=color)
            st.metric("Energy lost to dust now", f"{advice['soiling_loss_pct']:.1f} %")
            st.caption(
                f"Rain in the next 7 days: {rain:.0f} mm · "
                f"cleaning visit ≈ {money(advice['visit_cost_tnd'])}"
            )
            reason = advice["reason"]
            st.markdown(f"{reason[:1].upper()}{reason[1:]}.")

    if len(backtest):
        st.subheader("What each way of cleaning would have cost (2017-2025)")
        backtest["way"] = backtest["strategy"].map({k: v for k, v, _ in STRATEGIES})
        order = [v for _, v, _ in STRATEGIES]
        chart = (
            alt.Chart(backtest)
            .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
            .encode(
                y=alt.Y("way:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)),
                x=alt.X("mean(total_tnd_per_year):Q", title="TND per year (visits + lost energy)"),
                color=alt.Color(
                    "way:N",
                    sort=order,
                    scale=alt.Scale(domain=order, range=[c for _, _, c in STRATEGIES]),
                    legend=None,
                ),
                tooltip=[
                    alt.Tooltip("way:N", title="way of cleaning"),
                    alt.Tooltip("mean(total_tnd_per_year):Q", title="TND/year", format=",.0f"),
                    alt.Tooltip("mean(cleanings_per_year):Q", title="visits/year", format=".1f"),
                ],
            )
            .properties(height=220)
        )
        st.altair_chart(
            chart, width="stretch", alt="Yearly cost of each cleaning strategy, cheapest SolarOps"
        )
        st.caption("Average of the Tunisian cities, 10 kWp system. Shorter bar = cheaper.")

    how_to_read(
        "Dust builds up every dry day and lowers production. A good rain washes it off for free.",
        "SolarOps recommends a visit only when the energy recovered before the next rain "
        "is worth more than the visit.",
        "If rain is forecast in the next days, it says **wait for the rain** instead.",
    )
    with technical_details():
        rows = [
            {
                "site": table.loc[s, "label"],
                "dust loss %": a["soiling_loss_pct"],
                "clean at loss %": a["clean_at_loss_pct"],
                "last washing rain": a["last_washing_rain"],
                "rain next 7 days, mm": sum(d["mm"] for d in a["rain_next_days"]),
                "visit TND": a["visit_cost_tnd"],
                "dust rate %/day": a["soiling_rate_pct_per_day"],
                "tariff TND/kWh": a["tariff_tnd_per_kwh"],
            }
            for s, a in results.items()
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption(
            "Prices and the dust rate are sourced estimates (configs/monitoring.yaml), "
            "to be replaced by the installer's own figures."
        )
        if len(backtest):
            st.dataframe(backtest.drop(columns="way"), width="stretch", hide_index=True)
