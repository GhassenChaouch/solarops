"""Live monitoring page: the daily monitoring flow, as a client would follow it (Phase 8).

The data is historical, so the "live" feed is the replay simulator: each installation's
last year played back one day per run (src/solarops/pipelines/replay.py). The page says
so plainly, then shows what was caught, when, and what it cost.
"""

import altair as alt
import pandas as pd
import streamlit as st

from solarops.dashboard.client import ApiError
from solarops.dashboard.common import (
    EXPECTED,
    MEASURED,
    api_get,
    header,
    how_to_read,
    problem_scale,
    sites,
    technical,
    technical_details,
)
from solarops.dashboard.labels import money, problem

NEW_DAYS = 7  # "new this week"


def live_page() -> None:
    header("Live monitoring", "What has the system caught, day after day?", "sensors")
    try:
        status = api_get("/live")
    except ApiError as err:
        if err.status == 404:
            st.info(
                "No live monitoring is running. Start the demo replay with "
                "`uv run python scripts/run_replay.py start --inject`, then "
                "`uv run python scripts/run_replay.py days 30`.",
                icon=":material/play_circle:",
            )
            return
        st.error(err.detail, title=f"The API could not answer ({err.status or 'offline'})")
        return

    table = sites()
    live_sites = pd.DataFrame(status["sites"]).set_index("site_id")
    alerts = alerts_frame(status["alerts"], table, live_sites)
    total = int(live_sites["days_total"].max())

    st.info(
        f"**Demo replay, day {status['day']} of {total}.** Each installation's last year of "
        "real measurements is played back one day per run, exactly as a daily monitoring "
        "job would receive it. The detector only ever sees the days up to that day.",
        icon=":material/replay:",
    )
    if st.button("Refresh", icon=":material/refresh:"):
        api_get.clear()
        st.rerun()

    losses = alerts[alerts["kind"] != "over_performance"] if len(alerts) else alerts
    with st.container(horizontal=True):
        st.metric("Installations watched", len(live_sites), border=True)
        st.metric(
            f"New in the last {NEW_DAYS} days",
            int(alerts["is_new"].sum()) if len(alerts) else 0,
            border=True,
        )
        st.metric("Open problems", int(losses["open"].sum()) if len(losses) else 0, border=True)
        st.metric(
            "Value lost so far",
            money(float(losses["lost_tnd"].clip(lower=0).sum()) if len(losses) else 0.0),
            border=True,
            help="Energy lost to the problems found, at the STEG tariff",
        )

    st.subheader("Installations today")
    site_cards(live_sites, table, alerts)

    st.subheader("Problems, as they were reported")
    if alerts.empty:
        st.success("Nothing reported yet.", icon=":material/check_circle:")
    else:
        reported_table(alerts)

    st.subheader("Produced vs expected, day by day")
    site_chart(live_sites, table, alerts)

    proof(status["test_faults"], table)
    how_to_read(
        "**Day** and **Reported** give the replay day the problem was first raised (each "
        "installation replays its own year); **After** counts the days from its start.",
        "**Data check** means the meter reads more than expected: a sensor or data issue to "
        "look at, not a gain.",
        "The value lost is the energy the installation did not produce, at the STEG tariff.",
    )
    with technical_details():
        st.dataframe(pd.DataFrame(status["alerts"]), width="stretch")
        st.dataframe(live_sites, width="stretch")


def alerts_frame(rows: list[dict], table: pd.DataFrame, live_sites: pd.DataFrame) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["installation"] = frame["site_id"].map(table["label"])
    frame["problem"] = [problem(k).label for k in frame["kind"]]
    frame["action"] = [problem(k).action for k in frame["kind"]]
    today = pd.to_datetime(frame["site_id"].map(live_sites["today"]))
    first_seen = pd.to_datetime(frame["first_seen"])
    frame["is_new"] = first_seen > today - pd.Timedelta(days=NEW_DAYS)
    return frame


def site_cards(live_sites: pd.DataFrame, table: pd.DataFrame, alerts: pd.DataFrame) -> None:
    for n, (site_id, site) in enumerate(live_sites.iterrows()):
        if n % 4 == 0:
            cols = st.columns(4)
        mine = alerts[alerts["site_id"] == site_id] if len(alerts) else alerts
        open_losses = (
            mine[(mine["open"]) & (mine["kind"] != "over_performance")] if len(mine) else mine
        )
        with cols[n % 4].container(border=True, height="stretch"):
            st.markdown(f"**{table.loc[site_id, 'label']}**")
            st.caption(f"{pd.Timestamp(site['today']):%a %d %b %Y} · day {site['day']}")
            if len(open_losses):
                latest = open_losses.iloc[0]
                st.badge("Needs attention", icon=":material/error:", color="red")
                st.caption(f"{latest['problem']} since {pd.Timestamp(latest['start']):%d %b}")
            else:
                st.badge("All good", icon=":material/check_circle:", color="green")
                if len(mine):
                    last = mine.iloc[0]
                    st.caption(
                        f"Last: {last['problem']} ({pd.Timestamp(last['first_seen']):%d %b})"
                    )


def reported_table(alerts: pd.DataFrame) -> None:
    loss = alerts["kind"] != "over_performance"
    view = pd.DataFrame(
        {
            "Day": alerts["replay_day"],
            "Reported": pd.to_datetime(alerts["first_seen"]),
            "Installation": alerts["installation"],
            "Problem": alerts["problem"],
            "Started": pd.to_datetime(alerts["start"]),
            "After": alerts["days_to_report"],
            "Status": ["Still open" if o else "Ended" for o in alerts["open"]],
            "Energy lost": alerts["lost_kwh"].where(loss),
            "Cost": alerts["lost_tnd"].where(loss),
            "What to do": alerts["action"],
        }
    )
    st.dataframe(
        view,
        hide_index=True,
        width="stretch",
        column_config={
            "Day": st.column_config.NumberColumn(help="Replay day it was reported on"),
            "Reported": st.column_config.DateColumn(format="D MMM YYYY"),
            "Started": st.column_config.DateColumn(format="D MMM YYYY"),
            "After": st.column_config.NumberColumn(format="%d days", help="Reported - started"),
            "Energy lost": st.column_config.NumberColumn(format="%.0f kWh"),
            "Cost": st.column_config.NumberColumn(format="%.0f TND"),
            "What to do": st.column_config.TextColumn(width="large"),
        },
    )


def site_chart(live_sites: pd.DataFrame, table: pd.DataFrame, alerts: pd.DataFrame) -> None:
    options = list(live_sites.index)
    choice = st.segmented_control(
        "Installation",
        options,
        default=options[0],
        format_func=lambda s: table.loc[s, "label"],
        label_visibility="collapsed",
    )
    site_id = choice or options[0]
    try:
        days = pd.DataFrame(api_get("/live/daily", site_id=site_id, days=60))
    except ApiError as err:
        st.error(err.detail)
        return
    if days.empty:
        st.info("No usable day yet for this installation.")
        return
    days["date"] = pd.to_datetime(days["date"])
    bars = (
        alt.Chart(days)
        .mark_bar(color=MEASURED, opacity=0.75, cornerRadiusEnd=2)
        .encode(
            x=alt.X(
                "yearmonthdate(date):O", title=None, axis=alt.Axis(labelAngle=-45, format="%d %b")
            ),
            y=alt.Y("actual_kwh:Q", title="kWh per day"),
            tooltip=[
                alt.Tooltip("date:T", format="%d %b %Y", title="Day"),
                alt.Tooltip("actual_kwh:Q", format=".1f", title="Produced, kWh"),
                alt.Tooltip("expected_kwh:Q", format=".1f", title="Expected, kWh"),
            ],
        )
    )
    expected = (
        alt.Chart(days)
        .mark_line(color=EXPECTED, strokeWidth=2, point=alt.OverlayMarkDef(size=20, color=EXPECTED))
        .encode(x="yearmonthdate(date):O", y="expected_kwh:Q")
    )
    layers = [bars, expected]
    mine = alerts[alerts["site_id"] == site_id] if len(alerts) else alerts
    if len(mine):
        first = days["date"].min()
        spans = mine.assign(
            start=pd.to_datetime(mine["start"]).clip(lower=first),
            until=pd.to_datetime(mine["end"]).fillna(days["date"].max()),
        )
        spans = spans[spans["until"] >= first]
        if len(spans):
            layers.insert(
                0,
                alt.Chart(spans)
                .mark_rule(strokeWidth=3, opacity=0.8)
                .encode(
                    x="yearmonthdate(start):O",
                    color=alt.Color("problem:N", scale=problem_scale(), title="Problem"),
                    tooltip=["problem", "start", "first_seen"],
                ),
            )
    st.altair_chart(
        alt.layer(*layers).properties(height=320),
        width="stretch",
        alt="Produced (bars) and expected (line) energy per day, last 60 replay days",
    )
    st.caption(
        "Bars: produced. Line: what a healthy installation would have produced. "
        "Colored marks: the day a problem started."
    )


def proof(faults: list[dict], table: pd.DataFrame) -> None:
    """The test faults: how we know the detector works on this stream."""
    if not faults:
        return
    frame = pd.DataFrame(faults)
    reached = frame[frame["reached"]]
    caught = reached[reached["caught"]]
    title = f"How do we know it works? {len(caught)} of {len(reached)} test faults caught"
    with st.expander(title, icon=":material/verified:", expanded=technical()):
        st.markdown(
            "To prove the detection, one artificial fault was added to each installation's "
            "data stream at a random day the system did not know about. The table shows "
            "whether it was reported, and how fast."
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "Installation": frame["site_id"].map(table["label"]),
                    "Test fault": [problem(k).label for k in frame["kind"]],
                    "From": pd.to_datetime(frame["start"]),
                    "Caught": [
                        "Not reached yet" if not r else ("Yes" if c else "No")
                        for r, c in zip(frame["reached"], frame["caught"], strict=True)
                    ],
                    "After": frame["days_to_report"],
                    "Reported as": [problem(k).label if k else "" for k in frame["reported_as"]],
                }
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "From": st.column_config.DateColumn(format="D MMM YYYY"),
                "After": st.column_config.NumberColumn(format="%d days"),
            },
        )
        if len(caught):
            st.caption(f"Median time to report: {caught['days_to_report'].median():.0f} days.")
