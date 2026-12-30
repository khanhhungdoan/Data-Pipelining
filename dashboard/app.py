"""Finnish train punctuality dashboard.

Run locally:  streamlit run dashboard/app.py
Reads DATABASE_URL from the environment, .env, or Streamlit secrets.
"""

import importlib
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

import altair as alt
import psycopg
import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, for the ml package
import prediction_tab  # noqa: E402
import queries  # noqa: E402

# When Streamlit Cloud pulls new code it re-runs app.py, but a helper module that
# was already imported can stay cached in its old version. Reloading it on every
# run keeps app.py and queries.py in sync (it is a small file, so this is cheap).
queries = importlib.reload(queries)
prediction_tab = importlib.reload(prediction_tab)

load_dotenv()

# Categorical colours: fixed per category so a filter never repaints them.
CATEGORY_COLORS = {"Commuter": "#257de0", "Long-distance": "#f47230"}
COLOR_SCALE = alt.Scale(domain=list(CATEGORY_COLORS), range=list(CATEGORY_COLORS.values()))

st.set_page_config(page_title="Finnish train punctuality", layout="wide")


def database_url() -> str | None:
    url = os.environ.get("DATABASE_URL")
    if url:
        return url
    try:
        return st.secrets["DATABASE_URL"]
    except (FileNotFoundError, KeyError):  # no secrets file, or no DATABASE_URL in it
        return None


@st.cache_data(ttl=600, show_spinner=False)  # re-query at most every 10 minutes
def load(url: str):
    # 4 queries in total, so the page stays quick even over a long-distance connection.
    with psycopg.connect(url, connect_timeout=20) as conn:
        days = queries.available_days(conn)
        national = queries.national_daily(conn)
        runs = queries.recent_runs(conn)
        worst_all = queries.worst_stations_by_day(conn)
    worst = {
        (d, c): grp.drop(columns=["day", "category"]).reset_index(drop=True)
        for (d, c), grp in worst_all.groupby(["day", "category"])
    }
    return days, national, runs, worst


st.title("How punctual are Finnish passenger trains?")
st.caption(
    "Data: [Digitraffic](https://www.digitraffic.fi/en/railway-traffic/) by Fintraffic, CC BY 4.0. "
    "On time here means arriving less than 3 minutes late (a project choice, not the official definition)."
)

url = database_url()
if not url:
    st.error("DATABASE_URL is not set. See docs/setup.md for setup.")
    st.stop()

# The free hosted database sleeps when idle; the first visit can take a few seconds.
try:
    with st.spinner("Loading data (waking up the database if it was asleep)..."):
        days, national, runs, worst = load(url)
except psycopg.OperationalError:
    st.error("Could not reach the database right now. Please refresh in a minute.")
    st.stop()
if not days:
    st.info("No data yet. Run `python -m pipeline.sources.digitraffic_trains` first.")
    st.stop()

tab_punctuality, tab_prediction = st.tabs(["Punctuality", "Delay prediction"])

with tab_punctuality:
    # Filters, in one row above the charts.
    f1, f2, _ = st.columns([1, 1, 2])
    # Default to the latest complete day: today's numbers are still filling in.
    today_fi = datetime.now(ZoneInfo("Europe/Helsinki")).date()
    day = f1.selectbox(
        "Day",
        days[:60],
        index=1 if days[0] == today_fi and len(days) > 1 else 0,
        format_func=lambda d: d.strftime("%a %d %b %Y") + (" (so far)" if d == today_fi else ""),
    )
    category = f2.radio("Train type", list(CATEGORY_COLORS), horizontal=True)

    # Headline numbers for the chosen day, with change vs the day before.
    today_rows = national[national["day"] == day].set_index("category")
    prev_days = [d for d in days if d < day]
    prev_rows = national[national["day"] == prev_days[0]].set_index("category") if prev_days else None


    def metric(col, label, field, fmt, delta_color="normal"):
        if category not in today_rows.index:
            col.metric(label, "n/a")
            return
        value = today_rows.loc[category, field]
        delta = None
        if prev_rows is not None and category in prev_rows.index:
            delta = fmt.format(value - prev_rows.loc[category, field])
        col.metric(label, fmt.format(value), delta, delta_color=delta_color)


    k1, k2, k3 = st.columns(3)
    metric(k1, "On time", "on_time_pct", "{:.1f}%")
    metric(k2, "Average delay", "avg_delay_minutes", "{:.2f} min", delta_color="inverse")
    metric(k3, "Arrivals measured", "arrivals", "{:,.0f}", delta_color="off")  # more or fewer isn't good or bad

    left, right = st.columns(2)

    with left:
        st.subheader("On-time % per day")
        trend = (
            alt.Chart(national)
            .mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=64, filled=True))
            .encode(
                x=alt.X("day:T", title=None, axis=alt.Axis(format="%d %b", grid=False)),
                y=alt.Y("on_time_pct:Q", title="% arriving < 3 min late", scale=alt.Scale(zero=False)),
                color=alt.Color("category:N", scale=COLOR_SCALE, legend=alt.Legend(title=None, orient="top")),
                tooltip=[
                    alt.Tooltip("day:T", title="Day", format="%a %d %b"),
                    alt.Tooltip("category:N", title="Type"),
                    alt.Tooltip("on_time_pct:Q", title="On time %", format=".1f"),
                    alt.Tooltip("avg_delay_minutes:Q", title="Avg delay (min)", format=".2f"),
                    alt.Tooltip("arrivals:Q", title="Arrivals", format=","),
                ],
            )
            .properties(height=320)
        )
        st.altair_chart(trend, width="stretch")

    with right:
        st.subheader(f"Least punctual stations, {day:%d %b}")
        bars_df = worst.get((day, category))
        if bars_df is None or bars_df.empty:
            st.info("Not enough arrivals at any station for this selection.")
        else:
            bars = (
                alt.Chart(bars_df)
                .mark_bar(color=CATEGORY_COLORS[category], cornerRadiusEnd=4, size=18)
                .encode(
                    x=alt.X("on_time_pct:Q", title="% on time", scale=alt.Scale(domain=[0, 100]),
                              axis=alt.Axis(tickCount=5)),
                    y=alt.Y("station:N", sort="x", title=None),
                    tooltip=[
                        alt.Tooltip("station:N", title="Station"),
                        alt.Tooltip("on_time_pct:Q", title="On time %", format=".1f"),
                        alt.Tooltip("avg_delay_minutes:Q", title="Avg delay (min)", format=".2f"),
                        alt.Tooltip("arrivals:Q", title="Arrivals"),
                    ],
                )
                .properties(height=320)
            )
            st.altair_chart(bars, width="stretch")
            st.caption("Stations with at least 20 arrivals that day. Codes are Digitraffic station short codes (HKI = Helsinki).")

    with st.expander("Data table"):
        st.dataframe(national.sort_values(["day", "category"], ascending=[False, True]), hide_index=True)

    st.subheader("Pipeline health")
    st.dataframe(runs, hide_index=True)

with tab_prediction:
    prediction_tab.render(url)
