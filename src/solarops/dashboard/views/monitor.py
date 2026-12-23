"""Monitor pages: fleet overview, one installation's health, problems detected."""

from datetime import timedelta

import altair as alt
import pandas as pd
import streamlit as st

from solarops.dashboard.common import (
    BAD,
    EXPECTED,
    GOOD,
    KIND_COLORS,
    MEASURED,
    PHYSICS,
    WATCH,
    alerts_frame,
    api_get,
    header,
    how_to_read,
    local,
    problem_scale,
    real_losses,
    safely,
    sites,
    technical,
    technical_details,
)
from solarops.dashboard.labels import PROBLEMS, energy, health_band, money, problem

STATUS = {  # status -> (map color RGBA hex, badge color, icon)
    "Needs attention": ("#d03b3bcc", "red", "error"),
    "All good": ("#008a17cc", "green", "check_circle"),
    "Simulated": ("#7a7a7acc", "gray", "science"),
}


def fleet_page() -> None:
    header("Fleet overview", "Where are my installations, and which need attention?", "map")
    table = sites()
    alerts = alerts_frame()
    latest = alerts.sort_values("detected").groupby("site_id").last() if len(alerts) else None

    def status(site_id: str, row: pd.Series) -> str:
        if not row["has_measured_data"]:
            return "Simulated"
        if latest is not None and site_id in latest.index and latest.loc[site_id, "open"]:
            return "Needs attention"
        return "All good"

    table["status"] = [status(i, r) for i, r in table.iterrows()]
    table["color"] = table["status"].map(lambda s: STATUS[s][0])

    with st.container(horizontal=True):
        for name, (_, color, icon) in STATUS.items():
            st.metric(
                f":{color}[:material/{icon}:] {name}",
                int((table["status"] == name).sum()),
                border=True,
            )
    st.map(table, latitude="latitude", longitude="longitude", color="color", size=40000, height=360)
    st.markdown(
        ":red-badge[:material/error: Needs attention] :green-badge[:material/check_circle: "
        "All good] :gray-badge[:material/science: Simulated (Tunisian cities, no meter yet)]"
    )

    st.subheader("Installations")
    rank = {name: n for n, name in enumerate(STATUS)}  # most urgent first
    ordered = table.sort_values("status", key=lambda s: s.map(rank))
    for n, (site_id, site) in enumerate(ordered.iterrows()):
        if n % 3 == 0:
            cols = st.columns(3)  # one row of cards, same height
        _, color, icon = STATUS[site["status"]]
        with cols[n % 3].container(border=True, height="stretch"):
            st.markdown(f"**{site['label']}**")
            st.badge(site["status"], icon=f":material/{icon}:", color=color)
            last = ""
            if latest is not None and site_id in latest.index:
                row = latest.loc[site_id]
                state = "still open" if row["open"] else "resolved"
                last = f" · Last problem: {problem(row['kind']).label} ({state})"
            st.caption(f"{site['capacity_kwp']:,.1f} kWp{last}")

    with technical_details():
        st.dataframe(
            table[["name", "kind", "capacity_kwp", "status", "data_start", "data_end"]],
            width="stretch",
        )


def site_page() -> None:
    header(
        "Installation health",
        "Is this installation producing what it should?",
        "monitor_heart",
    )
    table = sites()
    measured = table[table["has_performance_model"]]
    if measured.empty:
        st.warning("No installation has a performance model yet: train the models first.")
        return
    col_site, col_start, col_end = st.columns([2, 1, 1])
    site_id = col_site.selectbox(
        "Installation", measured.index, format_func=lambda i: measured.loc[i, "label"]
    )
    site = measured.loc[site_id]
    end_default = pd.Timestamp(site["data_end"] or "2025-12").to_period("M").end_time.date()
    end = col_end.date_input("Last day", end_default)
    start = col_start.date_input("First day", end - timedelta(days=13))
    body = safely(api_get, "/expected", site_id=site_id, start=start, end=end)
    if body is None:
        return
    daily = pd.DataFrame(body["daily"])

    if len(daily):
        actual, expected = daily["actual_kwh"].sum(), daily["expected_kwh"].sum()
        score = 100 * actual / expected if expected else float("nan")
        band = health_band(score)
        missing = max(expected - actual, 0.0)
        with st.container(horizontal=True):
            st.metric("Health score", f"{score:.0f} %", border=True, help="Produced / expected")
            st.metric("Status", band, border=True)
            st.metric("Produced", energy(actual), border=True)
            st.metric("Missing vs expected", energy(missing), border=True)
        st.markdown(
            f"Over these {len(daily)} days the installation produced **{score:.0f} %** "
            f"of what the weather allowed: **{band.lower()}**."
        )

    hourly = pd.DataFrame(body["hourly"])
    hourly["time"] = local(hourly["time"], site["timezone"])
    names = {"actual_kw": "Measured", "expected_kw": "Expected for this weather"}
    if technical():
        names["physics_kw"] = "Physics only"
    long = hourly.melt("time", list(names), "series", "kW")
    long["series"] = long["series"].map(names)
    chart = (
        alt.Chart(long)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("time:T", title=None),
            y=alt.Y("kW:Q", title="Power, kW"),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(
                    domain=list(names.values()), range=[MEASURED, EXPECTED, PHYSICS][: len(names)]
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            strokeDash=alt.condition(
                alt.datum.series == "Physics only", alt.value([4, 3]), alt.value([1, 0])
            ),
            tooltip=["time:T", "series:N", alt.Tooltip("kW:Q", format=".2f")],
        )
        .properties(height=300)
    )
    chart = alt.layer(  # measurements drawn on top of the expectation
        chart.transform_filter(alt.datum.series != "Measured"),
        chart.transform_filter(alt.datum.series == "Measured"),
    )
    st.subheader("Hour by hour: measured vs expected")
    st.altair_chart(chart, width="stretch", alt="Measured and expected power, hour by hour")

    if len(daily):
        st.subheader("Day by day: health score")
        daily["score"] = (100 * daily["ratio"]).round(0)
        daily["status"] = daily["score"].map(health_band)
        bars = (
            alt.Chart(daily)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X(
                    "yearmonthdate(date):O",
                    title=None,
                    axis=alt.Axis(format="%d %b", labelAngle=0, labelOverlap=True),
                ),
                y=alt.Y("score:Q", title="% of expected"),
                color=alt.Color(
                    "status:N",
                    scale=alt.Scale(
                        domain=["Healthy", "Watch", "Needs attention"], range=[GOOD, WATCH, BAD]
                    ),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=[
                    "date:T",
                    alt.Tooltip("score:Q", title="% of expected"),
                    "status:N",
                    alt.Tooltip("actual_kwh:Q", title="produced kWh", format=".1f"),
                    alt.Tooltip("expected_kwh:Q", title="expected kWh", format=".1f"),
                ],
            )
        )
        rule = alt.Chart(pd.DataFrame({"y": [100]})).mark_rule(color=PHYSICS).encode(y="y:Q")
        st.altair_chart(
            (bars + rule).properties(height=220), width="stretch", alt="Daily health score"
        )

    how_to_read(
        "The **expected** line is what this installation should produce with the weather "
        "it actually had (sun, clouds, temperature). A model learned it from the site's history.",
        "**Health score** = what was produced ÷ what was expected. 100 % is normal; "
        "95 % or more is healthy, 85-95 % is worth watching, below 85 % needs attention.",
        "A few bad days after a storm are normal. Several bad days in a row raise an alert.",
    )

    site_alerts = alerts_frame(site_id=site_id)
    if len(site_alerts):
        st.subheader("Problems detected at this installation")
        alerts_table(site_alerts, table)

    with technical_details():
        st.caption(f"Expected from the '{body['feature_set']}' model (LightGBM + pvlib).")
        if body["in_sample"]:
            st.caption(
                "This period is inside the model's training data, so the expected line is a "
                "little optimistic here. The alerts use out-of-fold predictions instead."
            )
        st.dataframe(daily, width="stretch")


def alerts_table(frame: pd.DataFrame, table: pd.DataFrame) -> None:
    """Alerts in client wording, one row per problem."""
    view = pd.DataFrame(
        {
            "Installation": frame["site_id"].map(table["label"]),
            "Problem": frame["problem"],
            "Started": pd.to_datetime(frame["start"]),
            "Ended": [
                "Still open" if pd.isna(e) else f"{pd.Timestamp(e):%d %b %Y}" for e in frame["end"]
            ],
            "Output": frame["output_pct"],
            # a data check is a meter problem, not a loss: leave its cells empty
            "Energy lost": frame["lost_kwh"].where(frame["kind"] != "over_performance"),
            "Cost": frame["lost_tnd"].where(frame["kind"] != "over_performance"),
            "What to do": frame["action"],
        }
    )
    st.dataframe(
        view,
        hide_index=True,
        width="stretch",
        column_config={
            "Started": st.column_config.DateColumn(format="D MMM YYYY"),
            "Output": st.column_config.NumberColumn(
                format="%.0f %%", help="Production as % of expected during the problem"
            ),
            "Energy lost": st.column_config.NumberColumn(format="%.0f kWh"),
            "Cost": st.column_config.NumberColumn(
                format="%.0f TND", help="Lost energy at the STEG tariff"
            ),
            "What to do": st.column_config.TextColumn(width="large"),
        },
    )


def alerts_page() -> None:
    header(
        "Problems detected",
        "What went wrong, what did it cost, and what should be done?",
        "notifications",
    )
    table = sites()
    measured = table[table["has_measured_data"]]
    col_site, col_kind = st.columns([1, 2])
    site_id = col_site.selectbox(
        "Installation",
        ["all", *measured.index],
        format_func=lambda i: "All installations" if i == "all" else measured.loc[i, "label"],
    )
    kind = col_kind.pills(
        "Problem",
        list(KIND_COLORS),
        format_func=lambda k: problem(k).label,
        help="Pick one to filter; none selected shows all",
    )
    alerts = alerts_frame(site_id=None if site_id == "all" else site_id, kind=kind)
    if alerts.empty:
        st.info("No problem with these filters.", icon=":material/check_circle:")
        return

    losses = real_losses(alerts)
    with st.container(horizontal=True):
        st.metric("Problems", len(alerts), border=True)
        st.metric("Still open", int(alerts["open"].sum()), border=True)
        st.metric("Energy lost", energy(float(losses["lost_kwh"].fillna(0).sum())), border=True)
        st.metric("Value lost", money(float(losses["lost_tnd"].fillna(0).sum())), border=True)

    alerts["until"] = alerts["end"].fillna(alerts["detected"])
    alerts["installation"] = alerts["site_id"].map(table["label"])
    timeline = (
        alt.Chart(alerts)
        .mark_bar(height=12, cornerRadius=3)
        .encode(
            x=alt.X("start:T", title=None),
            x2="until:T",
            y=alt.Y("installation:N", title=None, axis=alt.Axis(labelLimit=260)),
            color=alt.Color(
                "problem:N",
                scale=problem_scale(),
                legend=alt.Legend(orient="top", title=None, columns=3, labelLimit=200),
            ),
            tooltip=[
                alt.Tooltip("installation:N", title="installation"),
                alt.Tooltip("problem:N", title="problem"),
                alt.Tooltip("start:T", title="started"),
                alt.Tooltip("detected:T", title="detected"),
                alt.Tooltip("end:T", title="ended"),
                alt.Tooltip("output_pct:Q", title="output, % of expected"),
                alt.Tooltip("lost_tnd:Q", title="cost, TND", format=",.0f"),
            ],
        )
        .properties(height=max(140, 60 * alerts["site_id"].nunique()))
    )
    st.subheader("When each problem happened")
    st.altair_chart(timeline, width="stretch", alt="Timeline of the problems per installation")

    st.subheader("Every problem, with what to do")
    alerts_table(alerts, table)

    with st.expander("What each problem means", icon=":material/help:"):
        for info in PROBLEMS.values():
            st.markdown(f":material/{info.icon}: **{info.label}**: {info.meaning} *{info.action}*")
        st.caption(
            "SolarOps compares each day's production with what the weather allowed. A drop "
            "that lasts several days raises an alert; its shape tells the cause. "
            '"Data check" is not counted in the energy lost.'
        )
    with technical_details():
        st.dataframe(alerts.drop(columns=["until", "installation"]), width="stretch")
