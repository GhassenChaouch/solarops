"""SolarOps dashboard (Streamlit). Every number comes from the API.

Run (API first, from the repo root, two terminals):
    uv run python -m uvicorn solarops.api.main:app
    uv run python -m streamlit run src/solarops/dashboard/app.py

Times are shown in each site's local time; the API speaks UTC.
"""

from datetime import timedelta
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from solarops.dashboard.client import ApiError, base_url, get, post

# One color per meaning, the same as in the notebooks (categorical slots in fixed order).
KIND_COLORS = {
    "dead_inverter": "#257de0",
    "partial_loss": "#f47230",
    "soiling": "#00b894",
    "shading": "#f2a600",
    "snow": "#ee7fac",
    "over_performance": "#008a17",
}
MEASURED, EXPECTED, PHYSICS = "#191919", "#257de0", "#999999"
STATUS_COLORS = {"open alert": "#d03b3b", "ok": "#008a17", "simulated": "#999999"}
ACTION_LABELS = {
    "clean_now": "Clean now",
    "wait_for_rain": "Wait for the rain",
    "not_yet": "Not yet",
}


# --- data from the API (cached so that page switches are instant) ----------------------


@st.cache_data(ttl=60)
def api_get(path: str, **params: Any) -> Any:
    return get(path, **params)


@st.cache_data(ttl=600)
def api_post(path: str, body_items: tuple) -> Any:
    return post(path, dict(body_items))


def safely(work, *args, **kwargs) -> Any | None:
    """Run an API call; show its error on the page instead of crashing."""
    try:
        return work(*args, **kwargs)
    except ApiError as err:
        st.error(f"API error {err.status or ''}: {err.detail}")
        return None


def sites() -> pd.DataFrame:
    return pd.DataFrame(api_get("/sites")).set_index("id")


def kind_scale() -> alt.Scale:
    return alt.Scale(domain=list(KIND_COLORS), range=list(KIND_COLORS.values()))


def local(times: pd.Series, tz: str) -> pd.Series:
    """UTC ISO strings -> naive local times, for display."""
    return pd.to_datetime(times, utc=True).dt.tz_convert(tz).dt.tz_localize(None)


# --- pages ------------------------------------------------------------------------------


def fleet_page() -> None:
    st.title("Fleet overview")
    table = sites()
    alerts = pd.DataFrame(api_get("/alerts"))
    latest = alerts.sort_values("detected").groupby("site_id").last() if len(alerts) else None

    def status(site_id: str, row: pd.Series) -> str:
        if not row["has_measured_data"]:
            return "simulated"
        if latest is not None and site_id in latest.index and latest.loc[site_id, "open"]:
            return "open alert"
        return "ok"

    table["status"] = [status(i, r) for i, r in table.iterrows()]
    table["color"] = table["status"].map(STATUS_COLORS)
    table["last alert"] = [
        f"{latest.loc[i, 'kind']} ({latest.loc[i, 'detected']})"
        if latest is not None and i in latest.index
        else ""
        for i in table.index
    ]
    cols = st.columns(3)
    cols[0].metric("Sites", len(table))
    cols[1].metric("Measured", int(table["has_measured_data"].sum()))
    cols[2].metric("Open alerts", int((table["status"] == "open alert").sum()))
    st.map(table, latitude="latitude", longitude="longitude", color="color", size=40000)
    st.caption(
        "Red: an alert still open at the end of the data. Green: no open alert. "
        "Grey: Tunisian sites with simulated production (no monitoring)."
    )
    st.dataframe(
        table[["name", "kind", "capacity_kwp", "status", "last alert", "data_start", "data_end"]],
        width="stretch",
    )


def site_page() -> None:
    st.title("Site detail: expected vs actual")
    table = sites()
    measured = table[table["has_performance_model"]]
    if measured.empty:
        st.warning("No site with a performance model: train the models (Phase 3) first.")
        return
    site_id = st.selectbox(
        "Site", measured.index, format_func=lambda i: f"{measured.loc[i, 'name']} ({i})"
    )
    site = measured.loc[site_id]
    end_default = pd.Timestamp(site["data_end"] or "2025-12").to_period("M").end_time.date()
    col1, col2 = st.columns(2)
    end = col2.date_input("Last day", end_default)
    start = col1.date_input("First day", end - timedelta(days=13))
    body = safely(api_get, "/expected", site_id=site_id, start=start, end=end)
    if body is None:
        return
    if body["in_sample"]:
        st.info(
            "This period is inside the model's training data: the expectation is optimistic "
            "(it partly learned any fault). Alerts use out-of-fold predictions instead."
        )
    hourly = pd.DataFrame(body["hourly"])
    hourly["time"] = local(hourly["time"], site["timezone"])
    long = hourly.melt("time", ["actual_kw", "expected_kw", "physics_kw"], "series", "kW")
    long["series"] = long["series"].map(
        {"actual_kw": "measured", "expected_kw": "expected (model)", "physics_kw": "physics only"}
    )
    chart = (
        alt.Chart(long)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("time:T", title=f"local time ({site['timezone']})"),
            y=alt.Y("kW:Q", title="AC power, kW"),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(
                    domain=["measured", "expected (model)", "physics only"],
                    range=[MEASURED, EXPECTED, PHYSICS],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            strokeDash=alt.condition(
                alt.datum.series == "physics only", alt.value([4, 3]), alt.value([1, 0])
            ),
            tooltip=["time:T", "series:N", alt.Tooltip("kW:Q", format=".2f")],
        )
        .properties(height=320)
    )
    # two layers so that the measurements are drawn on top of the model lines
    chart = alt.layer(
        chart.transform_filter(alt.datum.series != "measured"),
        chart.transform_filter(alt.datum.series == "measured"),
    )
    st.altair_chart(chart, width="stretch")

    daily = pd.DataFrame(body["daily"])
    if len(daily):
        st.subheader("Daily performance ratio (measured / expected)")
        base = alt.Chart(daily).encode(x=alt.X("date:T", title="local date"))
        points = base.mark_circle(size=80, color=MEASURED).encode(
            y=alt.Y("ratio:Q", title="ratio", scale=alt.Scale(zero=False)),
            tooltip=["date:T", "ratio:Q", "actual_kwh:Q", "expected_kwh:Q"],
        )
        rule = alt.Chart(pd.DataFrame({"y": [1.0]})).mark_rule(color=PHYSICS).encode(y="y:Q")
        st.altair_chart((rule + points).properties(height=220), width="stretch")
        st.caption(f"Expected from the '{body['feature_set']}' model.")

    site_alerts = safely(api_get, "/alerts", site_id=site_id)
    if site_alerts:
        st.subheader("Alerts at this site")
        st.dataframe(pd.DataFrame(site_alerts), width="stretch")


def alerts_page() -> None:
    st.title("Alerts")
    table = sites()
    col1, col2 = st.columns(2)
    site_id = col1.selectbox("Site", ["all", *table[table["has_measured_data"]].index])
    kind = col2.selectbox("Cause", ["all", *KIND_COLORS])
    alerts = pd.DataFrame(
        api_get(
            "/alerts",
            site_id=None if site_id == "all" else site_id,
            kind=None if kind == "all" else kind,
        )
    )
    if alerts.empty:
        st.info("No alert with these filters.")
        return
    alerts["until"] = alerts["end"].fillna(alerts["detected"])
    st.metric("Alerts", len(alerts))
    timeline = (
        alt.Chart(alerts)
        .mark_bar(height=10, cornerRadius=2)
        .encode(
            x=alt.X("start:T", title="date"),
            x2="until:T",
            y=alt.Y("site_id:N", title=None),
            color=alt.Color(
                "kind:N",
                scale=kind_scale(),
                legend=alt.Legend(orient="bottom", columns=3, title=None, labelLimit=200),
            ),
            tooltip=[
                "site_id",
                "kind",
                "start",
                "detected",
                "end",
                "mean_ratio",
                "lost_kwh_per_kwp",
            ],
        )
        .properties(height=max(120, 60 * alerts["site_id"].nunique()))
    )
    st.altair_chart(timeline, width="stretch")
    st.dataframe(alerts.drop(columns="until"), width="stretch")
    st.caption(
        "Over-performance (measured above expected) usually means a sensor or data problem. "
        "Snow: a loss starting within 3 days after snowfall."
    )


def cleaning_page() -> None:
    st.title("Cleaning plan (Tunisian sites)")
    st.caption(
        "Live: the last 92 days of rain give the dust since the last washing rain, the "
        "7-day forecast says whether rain will wash the panels for free. Prices and the dust "
        "rate are sourced estimates (configs/monitoring.yaml)."
    )
    table = sites()
    simulated = table[~table["has_measured_data"]]
    results = {}
    cols = st.columns(3)
    for n, (site_id, site) in enumerate(simulated.iterrows()):
        advice = safely(api_get, "/cleaning", site_id=site_id)
        if advice is None:
            continue
        results[site_id] = advice
        card = cols[n % 3].container(border=True)
        card.markdown(f"**{site['name']}**")
        card.markdown(f"### {ACTION_LABELS[advice['action']]}")
        card.markdown(f"Dust loss now: **{advice['soiling_loss_pct']:.1f} %**")
        card.caption(advice["reason"])
    if not results:
        return
    rows = [
        {
            "site": table.loc[s, "name"],
            "dust loss %": a["soiling_loss_pct"],
            "clean at loss %": a["clean_at_loss_pct"],
            "last washing rain": a["last_washing_rain"],
            "rain next 7 days, mm": sum(d["mm"] for d in a["rain_next_days"]),
            "visit TND": a["visit_cost_tnd"],
        }
        for s, a in results.items()
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    backtest = [
        {"site": table.loc[s, "name"], **row}
        for s, a in results.items()
        for row in (a["backtest"] or [])
    ]
    if backtest:
        st.subheader("What each strategy cost over 2017-2025 (10 kWp, TND per year)")
        frame = pd.DataFrame(backtest)
        order = [
            "never clean",
            "every 30 days",
            "every 90 days",
            "rule, no forecast",
            "rule + 7-day rain forecast",
        ]
        colors = ["#666666", "#f47230", "#f2a600", "#84b9f3", "#257de0"]
        chart = (
            alt.Chart(frame)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X(
                    "strategy:N", sort=order, title=None, axis=alt.Axis(labels=False, ticks=False)
                ),
                y=alt.Y("total_tnd_per_year:Q", title="cleaning + lost energy, TND/year"),
                color=alt.Color(
                    "strategy:N",
                    scale=alt.Scale(domain=order, range=colors),
                    legend=alt.Legend(orient="bottom", columns=3, title=None, labelLimit=250),
                ),
                tooltip=["site", "strategy", "cleanings_per_year", "total_tnd_per_year"],
            )
            .properties(width=150, height=200)
            .facet(facet=alt.Facet("site:N", title=None), columns=3)
        )
        st.altair_chart(chart)


def forecast_page() -> None:
    st.title("48-hour production forecast")
    table = sites()
    choices = {
        **{f"{r['name']}": i for i, r in table[~table["has_measured_data"]].iterrows()},
        "Other location": None,
    }
    pick = st.radio("Location", list(choices), horizontal=True)
    params: dict[str, Any]
    tz = "Africa/Tunis"
    if choices[pick] is None:
        col1, col2, col3 = st.columns(3)
        lat = col1.number_input("Latitude", -90.0, 90.0, 36.8065, format="%.4f")
        lon = col2.number_input("Longitude", -180.0, 180.0, 10.1815, format="%.4f")
        kwp = col3.number_input("kWp", 0.1, 10000.0, 10.0)
        params = {"lat": lat, "lon": lon, "kwp": kwp}
    else:
        params = {"site_id": choices[pick]}
        tz = table.loc[choices[pick], "timezone"]
    body = safely(api_get, "/forecast", **params)
    if body is None:
        return
    if body["site_id"] == "custom":
        tz = body["timezone"]
    hourly = pd.DataFrame(body["hourly"])
    hourly["time"] = local(hourly["time"], tz)
    cols = st.columns(len(body["daily"]))
    for col, day in zip(cols, body["daily"], strict=True):
        col.metric(day["date"], f"{day['kwh']:.1f} kWh")
    long = hourly.melt("time", ["kw", "physics_kw"], "series", "kW")
    long["series"] = long["series"].map({"kw": "forecast (model)", "physics_kw": "physics only"})
    power = (
        alt.Chart(long)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("time:T", title=f"local time ({tz})"),
            y=alt.Y("kW:Q", title="AC power, kW"),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(
                    domain=["forecast (model)", "physics only"], range=[EXPECTED, PHYSICS]
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            strokeDash=alt.condition(
                alt.datum.series == "physics only", alt.value([4, 3]), alt.value([1, 0])
            ),
            tooltip=["time:T", "series:N", alt.Tooltip("kW:Q", format=".2f")],
        )
        .properties(height=300)
    )
    clouds = (
        alt.Chart(hourly)
        .mark_area(color=PHYSICS, opacity=0.5)
        .encode(
            x=alt.X("time:T", title=None),
            y=alt.Y("cloud_cover_pct:Q", title="cloud cover %"),
            tooltip=["time:T", "cloud_cover_pct:Q", "precip_mm:Q"],
        )
        .properties(height=110)
    )
    st.altair_chart(alt.vconcat(power, clouds), width="stretch")
    method = (
        f"ML model ({body['model']}) on the latest Open-Meteo ECMWF forecast"
        if body["method"] == "model"
        else "physics only (no forecast model file found)"
    )
    st.caption(f"Issued {body['issued_at']} UTC. Method: {method}.")


def estimator_page() -> None:
    st.title("Savings estimator (sales quote)")
    table = sites()
    places = {r["name"]: i for i, r in table[~table["has_measured_data"]].iterrows()}
    with st.form("quote"):
        col1, col2, col3 = st.columns(3)
        place = col1.selectbox("City", [*places, "Other location"])
        lat = col2.number_input("Latitude (other)", -90.0, 90.0, 35.8256, format="%.4f")
        lon = col3.number_input("Longitude (other)", -180.0, 180.0, 10.6370, format="%.4f")
        col1, col2, col3 = st.columns(3)
        kwp = col1.number_input("System size, kWp", 0.5, 1000.0, 3.0, step=0.5)
        tilt = col2.number_input("Tilt, degrees", 0.0, 90.0, 30.0)
        consumption = col3.number_input(
            "Consumption, kWh per month", 0.0, 100000.0, 350.0, step=10.0
        )
        price = st.number_input(
            "System price, TND (0 = default price per kWp)", 0.0, 10_000_000.0, 0.0, step=500.0
        )
        submitted = st.form_submit_button("Estimate")
    if not submitted:
        st.caption(
            "Yield simulated with pvlib on 5 years of real weather; STEG bands; "
            "PROSOL subsidy estimate."
        )
        return
    body: dict[str, Any] = {
        "capacity_kwp": kwp,
        "tilt_deg": tilt,
        "monthly_consumption_kwh": [consumption],
        "price_tnd": price or None,
    }
    if place == "Other location":
        body |= {"latitude": lat, "longitude": lon}
    else:
        body["site_id"] = places[place]
    with st.spinner("Simulating 5 years of weather..."):
        quote = safely(api_post, "/estimate", tuple(sorted(body.items(), key=lambda kv: kv[0])))
    if quote is None:
        return
    payback = f"{quote['payback_years']} years" if quote["payback_years"] else "never"
    figures = [
        (
            "Production per year",
            f"{quote['yearly_kwh']:,.0f} kWh",
            f"A bad year (1 in 10): {quote['yearly_kwh_p90']:,.0f} kWh",
        ),
        (
            "Bill saving per year",
            f"{quote['saving_tnd_per_year']:,.0f} TND",
            f"STEG bill {quote['bill_before_tnd']:,.0f} TND -> {quote['bill_after_tnd']:,.0f} TND",
        ),
        (
            "Net price",
            f"{quote['net_price_tnd']:,.0f} TND",
            f"{quote['price_tnd']:,.0f} TND minus {quote['subsidy_tnd']:,.0f} TND PROSOL subsidy",
        ),
        (
            "Payback",
            payback,
            f"{quote['lifetime_years']}-year saving: {quote['lifetime_saving_tnd']:,.0f} TND",
        ),
    ]
    for row in (figures[:2], figures[2:]):
        for col, (label, value, detail) in zip(st.columns(2), row, strict=True):
            col.metric(label, value)
            col.caption(detail)
    if quote["credit_lost_kwh"] > 0.05 * quote["yearly_kwh"]:
        st.warning(
            f"{quote['credit_lost_kwh']:,.0f} kWh a year are produced beyond the consumption and "
            f"lost. A {quote['suggested_kwp']} kWp system matches this consumption."
        )
    months = pd.DataFrame(
        {
            "month": list(range(1, 13)) * 2,
            "kWh": quote["monthly_kwh"] + quote["consumption_kwh"],
            "series": ["solar production"] * 12 + ["consumption"] * 12,
        }
    )
    chart = (
        alt.Chart(months)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("month:O", title="month", axis=alt.Axis(labelAngle=0)),
            xOffset="series:N",
            y=alt.Y("kWh:Q", title="kWh per month"),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(
                    domain=["solar production", "consumption"], range=["#f2a600", "#257de0"]
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["month", "series", alt.Tooltip("kWh:Q", format=",.0f")],
        )
        .properties(height=280)
    )
    st.altair_chart(chart, width="stretch")
    st.caption(
        f"Weather years {quote['weather_years'][0]}-{quote['weather_years'][-1]}. "
        f"{quote['lifetime_years']}-year saving: {quote['lifetime_saving_tnd']:,.0f} TND "
        f"(today's tariffs, {quote['assumptions']['degradation_pct_per_year']} %/year "
        "degradation). "
        "Prices are estimates from public sources (configs/estimate.yaml)."
    )


# --- app --------------------------------------------------------------------------------


def sidebar_health() -> None:
    try:
        health = get("/health")
        st.sidebar.success(f"API {health['status']} ({len(health['models'])} models)")
    except ApiError as err:
        st.sidebar.error(f"API unavailable at {base_url()}")
        st.sidebar.caption(err.detail)
        st.stop()


def main() -> None:
    st.set_page_config(page_title="SolarOps", layout="wide")
    sidebar_health()
    pages = [
        st.Page(fleet_page, title="Fleet overview", url_path="fleet", default=True),
        st.Page(site_page, title="Site detail", url_path="site"),
        st.Page(alerts_page, title="Alerts", url_path="alerts"),
        st.Page(cleaning_page, title="Cleaning plan", url_path="cleaning"),
        st.Page(forecast_page, title="Forecast", url_path="forecast"),
        st.Page(estimator_page, title="Savings estimator", url_path="estimate"),
    ]
    st.navigation(pages).run()
    st.sidebar.caption(f"API: {base_url()}")


main()
