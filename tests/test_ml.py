"""Tests for the delay model: leakage rules, time split, baseline, end-to-end training."""

import random
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from ml import features
from ml.baseline import HistoricalRateBaseline
from ml.predict import build_row, predict, weather_hour
from ml.train import save, train
from pipeline.db import migrate


def test_dataset_sql_never_reads_how_the_train_actually_ran():
    sql = features.DATASET_SQL.lower()
    select_part = sql.split("from stops a")[0].split("select\n", 1)[1]
    # actual_time / delay may only appear in the label, never as a feature.
    assert "actual_time" not in select_part
    assert select_part.count("delay_minutes") == 1 and "as late" in select_part


def test_weather_hour_is_at_least_one_hour_before_arrival():
    arrival = datetime(2026, 12, 21, 10, 59, tzinfo=timezone.utc)
    assert weather_hour(arrival) == datetime(2026, 12, 21, 9, 0, tzinfo=timezone.utc)
    # FMI's value at 09:00 covers 08:00-09:00, which ended almost two hours before.
    assert arrival - weather_hour(arrival) >= timedelta(hours=1)


def test_time_split_tests_on_later_days_only():
    df = pd.DataFrame({"departure_date": [date(2026, 12, d) for d in range(1, 13)], "late": 0})
    train_df, test_df = features.time_split(df, test_fraction=0.25)
    assert train_df["departure_date"].max() < test_df["departure_date"].min()
    assert len(test_df) == 3


def test_baseline_smooths_and_falls_back():
    df = pd.DataFrame({"station": ["A"] * 10 + ["B"] * 10, "hour": [8] * 20,
                       "train_category": ["Commuter"] * 20})
    y = pd.Series([1] * 10 + [0] * 10)
    b = HistoricalRateBaseline(smoothing=10).fit(df, y)
    p = b.predict_proba(pd.DataFrame({"station": ["A", "B", "NEW"], "hour": [8, 8, 8],
                                      "train_category": ["Commuter"] * 3}))
    assert 0.5 < p[0] < 1.0  # pulled toward the global 50%, not a hard 100%
    assert 0.0 < p[1] < 0.5
    assert p[2] == pytest.approx(0.5)  # unseen station: global rate


def _insert_synthetic_history(conn, days=12):
    """Arrivals where evening trains at station LATE are usually late."""
    rnd = random.Random(0)
    rows = []
    for d in range(days):
        day = date(2026, 12, 1) + timedelta(days=d)
        for train_number in range(40):
            start = datetime(day.year, day.month, day.day, 5 + train_number % 18, tzinfo=timezone.utc)
            for i, station in enumerate(["ORIG", "LATE", "OK"]):
                t = start + timedelta(minutes=30 * i)
                p_late = 0.7 if station == "LATE" and t.hour >= 15 else 0.05
                delay = 6 if rnd.random() < p_late else 0
                for stop_type in ("ARRIVAL", "DEPARTURE"):
                    rows.append((day, train_number, "HL", "Commuter", "R", station, stop_type, t, t, delay, False))
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO train_stops (departure_date, train_number, train_type, train_category, commuter_line, "
            "station, stop_type, scheduled_time, actual_time, delay_minutes, cancelled) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            rows,
        )


def test_train_end_to_end_beats_constant_and_saves(db_conn, tmp_path):
    migrate(db_conn)
    _insert_synthetic_history(db_conn)
    bundle = train(db_conn, date(2026, 12, 1), date(2026, 12, 12))
    m = bundle["info"]["metrics"]
    assert m["model"]["roc_auc"] > 0.7  # the pattern is learnable despite noise and little data
    assert m["model"]["roc_auc"] > m["constant_train_rate"]["roc_auc"]
    assert bundle["info"]["train_period"][1] < bundle["info"]["test_period"][0]
    save(bundle, tmp_path)
    assert (tmp_path / "delay_model.joblib").exists() and (tmp_path / "metrics.json").exists()

    row = build_row("LATE", "Commuter", "HL", "R", datetime(2026, 12, 20, 17, 0, tzinfo=timezone.utc), 30, None)
    risky = predict(bundle, row)["probability_late"]
    row = build_row("LATE", "Commuter", "HL", "R", datetime(2026, 12, 20, 8, 0, tzinfo=timezone.utc), 30, None)
    calm = predict(bundle, row)["probability_late"]
    assert risky > calm
