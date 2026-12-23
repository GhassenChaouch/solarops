"""Sell pages: 48-hour forecast and the savings quote for a new customer."""

from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from solarops.dashboard.common import (
    CONSUMPTION,
    EXPECTED,
    GOOD,
    PHYSICS,
    SOLAR,
    api_get,
    api_post,
    header,
    how_to_read,
    local,
    safely,
    sites,
    technical,
    technical_details,
)
from solarops.dashboard.labels import cumulative_savings, energy, money, weather_word

OTHER = "Other location"


def forecast_page() -> None:
    header(
        "48-hour forecast",
        "How much will this installation produce in the next two days?",
        "wb_sunny",
    )
    table = sites()
    cities = {r["name"]: i for i, r in table[~table["has_measured_data"]].iterrows()}
    pick = st.segmented_control("Location", [*cities, OTHER], default=next(iter(cities)))
    pick = pick or next(iter(cities))
    params: dict[str, Any]
    tz = "Africa/Tunis"
    if pick == OTHER:
        col1, col2, col3 = st.columns(3)
        lat = col1.number_input("Latitude", -90.0, 90.0, 36.8065, format="%.4f")
        lon = col2.number_input("Longitude", -180.0, 180.0, 10.1815, format="%.4f")
        kwp = col3.number_input("System size, kWp", 0.1, 10000.0, 10.0)
        params = {"lat": lat, "lon": lon, "kwp": kwp}
    else:
        params = {"site_id": cities[pick]}
        tz = table.loc[cities[pick], "timezone"]
    with st.spinner("Reading the latest weather forecast..."):
        body = safely(api_get, "/forecast", **params)
    if body is None:
        return
    if body["site_id"] == "custom":
        tz = body["timezone"]
    hourly = pd.DataFrame(body["hourly"])
    hourly["time"] = local(hourly["time"], tz)
    daylight = hourly[hourly["ghi_wm2"] > 50]
    by_day = hourly.assign(day=hourly["time"].dt.date)
    rain = by_day.groupby("day")["precip_mm"].sum()
    clouds = daylight.assign(day=daylight["time"].dt.date).groupby("day")["cloud_cover_pct"].mean()

    st.caption(f"{body['capacity_kwp']:,.1f} kWp system · times are local ({tz})")
    with st.container(horizontal=True):
        for day in body["daily"]:
            date = pd.Timestamp(day["date"]).date()
            word, icon = weather_word(float(clouds.get(date, 100)), float(rain.get(date, 0)))
            st.metric(
                f":material/{icon}: {pd.Timestamp(date):%a %d %b} · {word}",
                energy(day["kwh"]),
                border=True,
            )

    names = {"kw": "Expected production"}
    if technical():
        names["physics_kw"] = "Physics only"
    long = hourly.melt("time", list(names), "series", "kW")
    long["series"] = long["series"].map(names)
    power = (
        alt.Chart(long)
        .mark_area(line={"color": EXPECTED, "strokeWidth": 2}, opacity=0.25)
        .encode(
            x=alt.X("time:T", title=None),
            y=alt.Y("kW:Q", title="Power, kW", stack=None),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(domain=list(names.values()), range=[EXPECTED, PHYSICS]),
                legend=alt.Legend(orient="top", title=None) if technical() else None,
            ),
            tooltip=["time:T", "series:N", alt.Tooltip("kW:Q", format=".2f")],
        )
        .properties(height=280)
    )
    cloud = (
        alt.Chart(hourly)
        .mark_area(color=PHYSICS, opacity=0.5)
        .encode(
            x=alt.X("time:T", title=None),
            y=alt.Y("cloud_cover_pct:Q", title="Clouds, %", scale=alt.Scale(domain=[0, 100])),
            tooltip=["time:T", "cloud_cover_pct:Q", "precip_mm:Q"],
        )
        .properties(height=90)
    )
    st.altair_chart(
        alt.vconcat(power, cloud), width="stretch", alt="Hourly production forecast and clouds"
    )
    how_to_read(
        "The blue area is the power expected each hour; the grey band below is the cloud cover.",
        "Each day's total is at the top. Clouds lower production; the forecast already "
        "accounts for them.",
        "Use it to plan maintenance on low days and to tell customers what to expect.",
    )
    with technical_details():
        method = (
            f"ML model ({body['model']}) on the latest Open-Meteo ECMWF forecast"
            if body["method"] == "model"
            else "physics only (no forecast model file found)"
        )
        st.caption(f"Issued {body['issued_at']} UTC. Method: {method}.")


def estimator_page() -> None:
    header(
        "Customer quote",
        "What will a solar system save this customer, and when does it pay for itself?",
        "request_quote",
    )
    table = sites()
    places = {r["name"]: i for i, r in table[~table["has_measured_data"]].iterrows()}
    place = st.selectbox("City", [*places, OTHER])
    with st.form("quote"):
        lat = lon = None
        if place == OTHER:
            col1, col2 = st.columns(2)
            lat = col1.number_input("Latitude", -90.0, 90.0, 35.8256, format="%.4f")
            lon = col2.number_input("Longitude", -180.0, 180.0, 10.6370, format="%.4f")
        col1, col2, col3 = st.columns(3)
        consumption = col1.number_input(
            "Electricity used, kWh per month", 0.0, 100000.0, 350.0, step=10.0
        )
        kwp = col2.number_input("System size, kWp", 0.5, 1000.0, 3.0, step=0.5)
        tilt = col3.number_input("Panel tilt, degrees", 0.0, 90.0, 30.0)
        price = st.number_input(
            "System price, TND (0 = our standard price per kWp)",
            0.0,
            10_000_000.0,
            0.0,
            step=500.0,
        )
        submitted = st.form_submit_button("Prepare the quote", icon=":material/calculate:")
    if not submitted:
        st.caption(
            "Production is simulated on 5 years of real local weather; savings use the "
            "STEG tariff bands and the PROSOL subsidy."
        )
        return
    body: dict[str, Any] = {
        "capacity_kwp": kwp,
        "tilt_deg": tilt,
        "monthly_consumption_kwh": [consumption],
        "price_tnd": price or None,
    }
    if place == OTHER:
        body |= {"latitude": lat, "longitude": lon}
    else:
        body["site_id"] = places[place]
    with st.spinner("Simulating 5 years of weather..."):
        quote = safely(api_post, "/estimate", tuple(sorted(body.items(), key=lambda kv: kv[0])))
    if quote is None:
        return
    show_quote(quote, kwp)


def show_quote(quote: dict[str, Any], kwp: float) -> None:
    payback = quote["payback_years"]
    life = quote["lifetime_years"]
    if payback:
        st.success(
            f"A {kwp:g} kWp system pays for itself in about **{payback:.0f} years**, then keeps "
            f"saving for the rest of its {life}-year life: "
            f"**{money(quote['lifetime_saving_tnd'])}** of bills avoided in total.",
            title="Good investment" if payback <= 8 else "Pays back slowly",
            icon=":material/savings:",
        )
    else:
        st.warning("At this consumption, the system never pays back.", icon=":material/warning:")

    with st.container(horizontal=True):
        st.metric(
            "Payback",
            f"{payback:.1f} years" if payback else "never",
            border=True,
            help="Net price ÷ first-year saving",
        )
        st.metric("Saving per year", money(quote["saving_tnd_per_year"]), border=True)
        st.metric(
            "Price after subsidy",
            money(quote["net_price_tnd"]),
            border=True,
            help=f"{money(quote['price_tnd'])} minus {money(quote['subsidy_tnd'])} PROSOL subsidy",
        )
        st.metric(
            "Production per year",
            energy(quote["yearly_kwh"]),
            border=True,
            help=f"A bad year (1 in 10): {energy(quote['yearly_kwh_p90'] or 0)}",
        )
    st.markdown(
        f"STEG bill: **{money(quote['bill_before_tnd'])}** a year today → "
        f"**{money(quote['bill_after_tnd'])}** with solar."
    )
    if quote["credit_lost_kwh"] > 0.05 * quote["yearly_kwh"]:
        st.warning(
            f"{energy(quote['credit_lost_kwh'])} a year would be produced beyond what the home "
            f"uses and be lost. A {quote['suggested_kwp']} kWp system matches this consumption.",
            title="System larger than needed",
        )

    degradation = float(quote["assumptions"]["degradation_pct_per_year"])
    balance = cumulative_savings(quote["net_price_tnd"], quote["yearly_saving_tnd"])
    money_line = pd.DataFrame({"year": range(len(balance)), "TND": balance})
    money_line["side"] = money_line["TND"].map(lambda v: "paid back" if v >= 0 else "paying back")
    col_money, col_months = st.columns(2)
    with col_money:
        st.subheader("Money balance over the years")
        bars = (
            alt.Chart(money_line)
            .mark_bar(cornerRadius=2)
            .encode(
                x=alt.X(
                    "year:O",
                    title="year",
                    axis=alt.Axis(labelAngle=0, values=list(range(0, life + 1, 5))),
                ),
                y=alt.Y("TND:Q", title="TND (savings minus price)"),
                color=alt.Color(
                    "side:N",
                    scale=alt.Scale(domain=["paying back", "paid back"], range=["#d03b3b", GOOD]),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=["year", "side", alt.Tooltip("TND:Q", format=",.0f")],
            )
            .properties(height=280)
        )
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=PHYSICS).encode(y="y:Q")
        st.altair_chart(bars + zero, width="stretch", alt="Money balance crosses zero at payback")
        st.caption(f"Includes {degradation:g} %/year panel ageing, at today's STEG tariffs.")
    with col_months:
        st.subheader("Solar production vs consumption")
        months = pd.DataFrame(
            {
                "month": [f"{m:%b}" for m in pd.date_range("2025-01-01", periods=12, freq="MS")]
                * 2,
                "kWh": quote["monthly_kwh"] + quote["consumption_kwh"],
                "series": ["Solar production"] * 12 + ["Consumption"] * 12,
            }
        )
        order = list(months["month"][:12])
        chart = (
            alt.Chart(months)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("month:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
                xOffset="series:N",
                y=alt.Y("kWh:Q", title="kWh per month"),
                color=alt.Color(
                    "series:N",
                    scale=alt.Scale(
                        domain=["Solar production", "Consumption"], range=[SOLAR, CONSUMPTION]
                    ),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=["month", "series", alt.Tooltip("kWh:Q", format=",.0f")],
            )
            .properties(height=280)
        )
        st.altair_chart(chart, width="stretch", alt="Monthly solar production and consumption")
    with technical_details():
        st.caption(
            f"Weather years {quote['weather_years'][0]}-{quote['weather_years'][-1]}. "
            "Prices are estimates from public sources (configs/estimate.yaml)."
        )
        st.json(quote, expanded=False)
