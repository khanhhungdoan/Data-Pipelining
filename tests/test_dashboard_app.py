"""Smoke test: run the real dashboard script against a real database.

This catches the bug a reviewer hit on the live app, where app.py called
queries.worst_stations_by_day() but the queries module Streamlit had loaded
didn't define it (AttributeError). Unit tests of queries.py alone can't see a
mismatch between the two files; running app.py end to end does.
"""

from datetime import date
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


def test_dashboard_renders_without_errors(app_db_url):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert at.title[0].value == "How punctual are Finnish passenger trains?"
    labels = [m.label for m in at.metric]
    assert labels[:3] == ["On time", "Average delay", "Arrivals measured"]
    assert "Model: chance of 3+ min late" in labels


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
