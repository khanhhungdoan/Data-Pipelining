"""Smoke test: run the real dashboard script against a real database.

This catches the bug a reviewer hit on the live app, where app.py called
queries.worst_stations_by_day() but the queries module Streamlit had loaded
didn't define it (AttributeError). Unit tests of queries.py alone can't see a
mismatch between the two files; running app.py end to end does.
"""

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from pipeline.db import migrate
from pipeline.sources import digitraffic_trains as dt
from tests.test_digitraffic_trains import SAMPLE

APP = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")


@pytest.fixture(autouse=True)
def fresh_cache():
    """The app caches query results for 10 minutes; each test needs a clean start."""
    st.cache_data.clear()
    yield
    st.cache_data.clear()


@pytest.fixture
def app_db_url(db_conn, monkeypatch):
    """Load the sample data into the test schema and point the app at it."""
    migrate(db_conn)
    dt.run(db_conn, [date(2026, 12, 19), date(2026, 12, 20)], fetch=lambda d: SAMPLE,
           today=date(2026, 12, 21))
    info = db_conn.info
    url = (f"postgresql://{info.user}:{info.password or ''}@{info.host}:{info.port}/{info.dbname}"
           "?options=-csearch_path%3Dtest_pipeline")
    monkeypatch.setenv("DATABASE_URL", url)
    return url


def _add_current_weather_for_tampere(conn):
    """The prediction tab defaults to Tampere, one hour from now; give it weather."""
    ws = "61.49911,23.76208"
    hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    conn.execute("INSERT INTO weather_stations VALUES (%s, 61.5, 23.76)", (ws,))
    conn.execute("INSERT INTO train_stations VALUES ('TPE', 'Tampere', 61.5, 23.77, true, %s, 0.5)", (ws,))
    conn.execute("INSERT INTO weather_observations (station_id, obs_time, temperature_c, wind_speed_ms, "
                 "precip_mm) VALUES (%s, %s, -7, 4, 0)", (ws, hour - timedelta(hours=1)))


def test_dashboard_renders_without_errors(app_db_url, db_conn):
    _add_current_weather_for_tampere(db_conn)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert at.title[0].value == "How punctual are Finnish passenger trains?"
    labels = [m.label for m in at.metric]
    assert labels[:3] == ["On time", "Average delay", "Arrivals measured"]
    assert "Model: chance of 3+ min late" in labels


def test_prediction_tab_refuses_to_guess_without_weather(app_db_url):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Model: chance of 3+ min late" not in [m.label for m in at.metric]
    assert any("No weather observation" in i.value for i in at.info)


def test_dashboard_switching_filters_works(app_db_url):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.radio[0].set_value("Long-distance").run()
    assert not at.exception, [e.value for e in at.exception]
    at.selectbox[0].select_index(len(at.selectbox[0].options) - 1).run()
    assert not at.exception, [e.value for e in at.exception]


def test_dashboard_shows_message_when_db_is_empty(db_conn, monkeypatch):
    migrate(db_conn)  # tables exist but hold no rows
    info = db_conn.info
    monkeypatch.setenv("DATABASE_URL",
                       f"postgresql://{info.user}:{info.password or ''}@{info.host}:{info.port}/{info.dbname}"
                       "?options=-csearch_path%3Dtest_pipeline")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert "No data yet" in at.info[0].value


def test_prediction_tab_reloads_the_model_when_the_file_changes(tmp_path, monkeypatch):
    """Streamlit Cloud pulls new code without restarting, so a cached model must be
    keyed on the file. Before this fix the live tab kept old metrics after a retrain
    and crashed with a KeyError on 25 Dec 2026."""
    import os

    import joblib

    from dashboard import prediction_tab
    from ml.predict import MODEL_PATH

    model_file = tmp_path / "delay_model.joblib"
    original = joblib.load(MODEL_PATH)
    joblib.dump(original, model_file)
    monkeypatch.setattr(prediction_tab, "MODEL_PATH", model_file)
    assert prediction_tab.bundle()["info"]["trained_at"] == original["info"]["trained_at"]

    original["info"]["trained_at"] = "retrained"
    joblib.dump(original, model_file)
    os.utime(model_file, ns=(1, 1))  # make sure the modification time changes
    assert prediction_tab.bundle()["info"]["trained_at"] == "retrained"
    st.cache_resource.clear()
