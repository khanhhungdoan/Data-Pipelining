"""The "Delay prediction" tab: try the model and see how good it is."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
import psycopg
import streamlit as st

from ml.features import WEATHER_MAX_AGE_HOURS
from ml.predict import MODEL_PATH, build_row, known_categories, lookup_weather, predict, weather_hour

FINLAND = ZoneInfo("Europe/Helsinki")
TRAIN_TYPES = {  # as seen in the data
    "Commuter": ["HL", "HV"],
    "Long-distance": ["IC", "S", "HDM", "PYO", "H", "MUS", "MV"],
}


def bundle():
    # Keyed on the model file's size and modification time. Streamlit Cloud pulls new
    # code without restarting the process, so a plain cached load kept serving the
    # old model and metrics after a retrain (and the old metrics lacked new keys).
    stat = MODEL_PATH.stat()
    return _load_model(stat.st_mtime_ns, stat.st_size)


@st.cache_resource(max_entries=1)
def _load_model(mtime_ns: int, size: int):
    return joblib.load(MODEL_PATH)


@st.cache_data(ttl=3600, show_spinner=False)
def station_names(url: str) -> dict[str, str]:
    try:
        with psycopg.connect(url, connect_timeout=20) as conn:
            return dict(conn.execute("SELECT station, name FROM train_stations").fetchall())
    except psycopg.Error:
        return {}  # weather tables not loaded yet: fall back to codes


@st.cache_data(ttl=3600, show_spinner=False)
def services_at(url: str, station: str) -> dict[str, list[str]]:
    """Which train types and commuter lines actually arrive at this station (recent data)."""
    try:
        with psycopg.connect(url, connect_timeout=20) as conn:
            rows = conn.execute(
                """
                SELECT train_category, train_type, coalesce(commuter_line, '') , count(*)
                FROM train_stops WHERE station = %s AND stop_type = 'ARRIVAL'
                GROUP BY 1, 2, 3 ORDER BY 4 DESC
                """,
                (station,),
            ).fetchall()
    except psycopg.Error:
        return {}
    out: dict[str, list[str]] = {}
    for cat, ttype, line, _ in rows:
        out.setdefault(cat, [])
        out.setdefault(f"{cat}:types", [])
        if line and line not in out[cat]:
            out[cat].append(line)
        if ttype not in out[f"{cat}:types"]:
            out[f"{cat}:types"].append(ttype)
    return out


def _diff(d: dict) -> str:
    return f"{d['difference']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f})"


def fmt(value, unit: str) -> str:
    return "n/a" if value is None else f"{value} {unit}"


def render(url: str) -> None:
    b = bundle()
    info = b["info"]
    cats = known_categories(b)
    names = station_names(url)

    st.subheader("Will this train arrive 3+ minutes late?")
    st.caption(
        "Uses only what is known one hour before the scheduled arrival: the timetable "
        "and the latest weather near the station. It does not know how the train is running right now."
    )

    stations = sorted(cats["station"], key=lambda s: names.get(s, s))
    default = stations.index("TPE") if "TPE" in stations else 0
    c1, c2, c3 = st.columns(3)
    station = c1.selectbox("Arrival station", stations, index=default,
                           format_func=lambda s: f"{names[s]} ({s})" if s in names else s)
    category = c2.radio("Train", list(TRAIN_TYPES), horizontal=True, key="pred_category")
    services = services_at(url, station)
    if services and f"{category}:types" not in services:
        st.info(f"No {category.lower()} trains arrived at this station in the recent data. Pick another station or train.")
        return
    train_type = c3.selectbox("Train type", services.get(f"{category}:types") or TRAIN_TYPES[category])

    c4, _, _ = st.columns(3)
    c7, c5, c6 = st.columns(3)
    now = datetime.now(FINLAND) + timedelta(hours=1)
    day = c7.date_input("Arrival date", value=now.date())
    time_ = c5.time_input("Scheduled arrival (Finnish time)", value=now.time().replace(second=0, microsecond=0))
    trip_minutes = c6.number_input("Minutes since the train's first stop", min_value=0, max_value=900,
                                   value=90 if category == "Long-distance" else 20, step=5)
    line = None
    if category == "Commuter":
        lines = services.get("Commuter") or [l for l in cats["commuter_line"] if l != "none"]
        line = c4.selectbox("Commuter line", lines)

    scheduled = datetime.combine(day, time_, tzinfo=FINLAND)
    weather = None
    try:
        with psycopg.connect(url, connect_timeout=20) as conn:
            weather = lookup_weather(conn, station, scheduled)
    except psycopg.Error:
        st.warning("Could not reach the database for the weather, so no prediction was made.")
        return
    if weather is None:
        # Same rule as the API: the model was trained only on rows with weather,
        # so it doesn't guess without it.
        st.info(
            f"No weather observation for this station in the {WEATHER_MAX_AGE_HOURS} hours before "
            f"{weather_hour(scheduled).astimezone(FINLAND):%d %b %H:%M}. The model only predicts up to a few "
            "hours past the newest loaded weather. Try an earlier arrival time."
        )
    else:
        result = predict(b, build_row(station, category, train_type, line, scheduled, trip_minutes, weather))
        m1, m2 = st.columns(2)
        m1.metric("Model: chance of 3+ min late", f"{result['probability_late']:.0%}")
        m2.metric("Baseline: historical late rate", f"{result['baseline_probability']:.0%}",
                  help="How often arrivals at this station, hour and train category were late in the training period.")
        st.caption(
            f"Weather used: {fmt(weather['temperature_c'], '°C')}, wind {fmt(weather['wind_speed_ms'], 'm/s')}, "
            f"rain {fmt(weather['precip_mm'], 'mm/h')}, observed at "
            f"{datetime.fromisoformat(weather['obs_time']).astimezone(FINLAND):%d %b %H:%M} at an FMI station "
            f"{weather['weather_station_distance_km']} km away."
        )

    st.subheader("How good is the model?")
    m = info["metrics"]
    rows = []
    for cat, c in m["by_category"].items():
        d = c["model_vs_baseline"]
        rows.append({
            "Trains": cat,
            "Test arrivals": f"{c['test_arrivals']:,}",
            "Late": f"{c['late_rate']:.1%}",
            "Avg. precision model": f"{c['model']['average_precision']:.3f}",
            "Avg. precision baseline": f"{c['baseline_historical_rate']['average_precision']:.3f}",
            "Difference (95% interval)": _diff(d["average_precision"]),
            "ROC AUC model": f"{c['model']['roc_auc']:.3f}",
            "ROC AUC baseline": f"{c['baseline_historical_rate']['roc_auc']:.3f}",
            "ROC AUC difference (95% interval)": _diff(d["roc_auc"]),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        f"Trained on {info['train_period'][0]} to {info['train_period'][1]} "
        f"({info['train_arrivals']:,} arrivals), tested on the later days {info['test_period'][0]} to "
        f"{info['test_period'][1]}. Baseline = how often arrivals at that station, hour and train category "
        "were late in training. The model is clearly better at spotting the arrivals that end up late "
        "(average precision). For commuter trains its overall ranking (ROC AUC) is only slightly better and the "
        "95% interval includes zero; for long-distance trains it is reliably better. Intervals come from "
        "resampling whole train runs 2,000 times."
    )
