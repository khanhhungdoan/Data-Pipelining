"""Tests for the delay model: leakage rules, time split, baseline, end-to-end training."""

import random
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from ml import features
from ml.baseline import HistoricalRateBaseline
from ml.predict import build_row, lookup_weather, predict, weather_hour
from ml.train import markdown_summary, save, train
from pipeline.db import migrate


def test_feature_sql_never_reads_how_the_train_actually_ran():
    sql = features.REFRESH_SQL.lower()
    select_part = sql.split("from stops a")[0].split("select\n", 1)[1]
    # actual_time / delay may only appear in the label, never as a feature.
    assert "actual_time" not in select_part
    assert select_part.count("delay_minutes") == 1


def test_feature_sql_uses_the_same_weather_rule_as_serving():
    sql = features.REFRESH_SQL
    assert "o.obs_time <= date_trunc('hour', a.scheduled_time - interval '1 hour', 'UTC')" in sql
    assert f"interval '{features.WEATHER_MAX_AGE_HOURS} hours'" in sql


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


WS = "61.00000,24.00000"


def _insert_synthetic_history(conn, days=12):
    """Arrivals where evening trains at station LATE are usually late, plus hourly
    weather for the nearest (only) weather station."""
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
        cur.execute("INSERT INTO weather_stations VALUES (%s, 61, 24)", (WS,))
        cur.executemany("INSERT INTO train_stations (station, name, lat, lon, passenger_traffic, "
                        "weather_station_id, weather_distance_km) VALUES (%s, %s, 61, 24, true, %s, 1.0)",
                        [(s, s, WS) for s in ["ORIG", "LATE", "OK"]])
        first = datetime(2026, 11, 30, tzinfo=timezone.utc)
        # Every other hour only, so the "latest observation within 6 hours" rule is exercised.
        cur.executemany("INSERT INTO weather_observations (station_id, obs_time, temperature_c, wind_speed_ms, "
                        "precip_mm) VALUES (%s, %s, %s, %s, NULL)",
                        [(WS, first + timedelta(hours=h), -5.0 + h % 7, 3.0) for h in range(0, 24 * 16, 2)])
    features.refresh_feature_table(conn, date(2026, 12, 1), date(2026, 12, 1) + timedelta(days=days - 1))


def test_feature_table_picks_latest_weather_within_the_window(db_conn):
    migrate(db_conn)
    _insert_synthetic_history(db_conn, days=2)
    rows = db_conn.execute(
        "SELECT scheduled_time, weather_obs_time FROM ml_arrivals ORDER BY scheduled_time").fetchall()
    assert len(rows) == 2 * 40 * 3
    for scheduled, obs in rows:
        target = weather_hour(scheduled)
        assert obs <= target and target - obs < timedelta(hours=2)  # weather only every 2 hours
    # Rerunning is safe (upsert) and doesn't duplicate rows.
    features.refresh_feature_table(db_conn, date(2026, 12, 1), date(2026, 12, 2))
    assert db_conn.execute("SELECT count(*) FROM ml_arrivals").fetchone()[0] == 2 * 40 * 3


def test_feature_table_survives_pruning_of_raw_stops(db_conn):
    migrate(db_conn)
    _insert_synthetic_history(db_conn, days=2)
    db_conn.execute("DELETE FROM train_stops")
    assert db_conn.execute("SELECT count(*) FROM ml_arrivals").fetchone()[0] == 2 * 40 * 3


def test_training_refuses_a_start_older_than_the_data(db_conn):
    migrate(db_conn)
    _insert_synthetic_history(db_conn, days=3)
    with pytest.raises(features.NotEnoughHistory, match="before the oldest available day 2026-12-01"):
        features.load_dataset(db_conn, date(2026, 11, 16), date(2026, 12, 3))
    db_conn.execute("DELETE FROM ml_arrivals")
    with pytest.raises(features.NotEnoughHistory, match="empty"):
        features.load_dataset(db_conn, date(2026, 12, 1), date(2026, 12, 3))


def test_train_end_to_end_beats_constant_and_saves(db_conn, tmp_path):
    migrate(db_conn)
    _insert_synthetic_history(db_conn)
    bundle = train(db_conn, date(2026, 12, 1), date(2026, 12, 12), n_boot=30)
    m = bundle["info"]["metrics"]
    overall = m["overall"]
    assert overall["model"]["roc_auc"] > 0.7  # the pattern is learnable despite noise and little data
    assert overall["model"]["roc_auc"] > overall["constant_train_rate"]["roc_auc"]
    for metric in ["roc_auc", "average_precision"]:
        d = overall["model_vs_baseline"][metric]
        assert d["ci95"][0] <= d["difference"] <= d["ci95"][1]
    assert "Commuter" in m["by_category"]
    assert bundle["info"]["train_period"][1] < bundle["info"]["test_period"][0]
    # The monthly workflow's job summary works on real train() output, not only on test fakes.
    assert "| Commuter |" in markdown_summary(bundle["info"])
    save(bundle, tmp_path)
    assert (tmp_path / "delay_model.joblib").exists() and (tmp_path / "metrics.json").exists()

    weather = {"temperature_c": -3.0, "wind_speed_ms": 3.0, "precip_mm": None}
    row = build_row("LATE", "Commuter", "HL", "R", datetime(2026, 12, 20, 17, 0, tzinfo=timezone.utc), 30, weather)
    risky = predict(bundle, row)["probability_late"]
    row = build_row("LATE", "Commuter", "HL", "R", datetime(2026, 12, 20, 8, 0, tzinfo=timezone.utc), 30, weather)
    calm = predict(bundle, row)["probability_late"]
    assert risky > calm


def test_lookup_weather_uses_the_training_rule(db_conn):
    migrate(db_conn)
    _insert_synthetic_history(db_conn, days=1)
    # Arrival 10:30 UTC -> target hour 09:00; observations exist only at even hours -> 08:00.
    w = lookup_weather(db_conn, "LATE", datetime(2026, 12, 1, 10, 30, tzinfo=timezone.utc))
    assert datetime.fromisoformat(w["obs_time"]) == datetime(2026, 12, 1, 8, tzinfo=timezone.utc)
    # More than 6 hours after the last observation: no weather, no prediction.
    assert lookup_weather(db_conn, "LATE", datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)) is None


def test_bootstrap_interval_is_wide_for_few_clusters_and_contains_the_estimate():
    import numpy as np

    from ml.evaluation import bootstrap_differences
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    p_model = y * 0.3 + rng.random(400)
    p_base = rng.random(400)
    many = bootstrap_differences(y, p_model, p_base, clusters=np.arange(400), n_boot=300)
    few = bootstrap_differences(y, p_model, p_base, clusters=np.arange(400) % 8, n_boot=300)
    for metric in ["roc_auc", "average_precision"]:
        m, f = many[metric], few[metric]
        assert m["ci95"][0] <= m["difference"] <= m["ci95"][1]
        assert m["ci95"][0] > 0  # clearly better with 400 independent rows
        assert f["ci95"][1] - f["ci95"][0] > m["ci95"][1] - m["ci95"][0]


def test_fast_bootstrap_metrics_match_sklearn_including_ties_and_repeats():
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score

    from ml.evaluation import _Ranked
    rng = np.random.default_rng(2)
    y = (rng.random(5000) < 0.1).astype(int)
    p = np.round(y * 0.2 + rng.random(5000), 2)  # rounding creates many ties, like the baseline
    w = rng.integers(0, 3, 5000)                 # row i drawn w[i] times, some not at all
    idx = np.repeat(np.arange(5000), w)
    auc, ap = _Ranked(y, p).auc_and_ap(w.astype(float))
    assert auc == pytest.approx(roc_auc_score(y[idx], p[idx]), abs=1e-12)
    assert ap == pytest.approx(average_precision_score(y[idx], p[idx]), abs=1e-12)


def _info(ap_ci, auc_ci):
    d = {"model_vs_baseline": {"average_precision": {"difference": sum(ap_ci) / 2, "ci95": ap_ci},
                               "roc_auc": {"difference": sum(auc_ci) / 2, "ci95": auc_ci}}}
    return {"metrics": {"by_category": {"Commuter": d}}}


def test_retrain_gate_decides_on_intervals_not_point_estimates():
    from ml.train import beats_baseline
    # Clearly better average precision, ROC AUC gap within noise: passes.
    assert beats_baseline(_info([0.10, 0.13], [-0.005, 0.025])) == []
    # Average precision gap within noise: fails.
    assert "average precision" in beats_baseline(_info([-0.01, 0.03], [0.01, 0.03]))[0]
    # ROC AUC clearly worse: fails even with good average precision.
    assert "ROC AUC clearly worse" in beats_baseline(_info([0.10, 0.13], [-0.03, -0.01]))[0]


def test_retrain_gate_fails_when_a_category_could_not_be_evaluated():
    from ml.train import beats_baseline
    info = _info([0.10, 0.13], [0.01, 0.03])
    info["metrics"]["skipped_categories"] = ["Long-distance"]
    assert "Long-distance: could not be evaluated" in beats_baseline(info)[0]
    assert beats_baseline({"metrics": {"by_category": {}}}) == ["No train category could be evaluated"]


def test_evaluate_lists_a_category_whose_test_arrivals_are_all_on_time():
    from ml.train import evaluate

    import numpy as np

    class FakeModel:  # any scores will do; only the category handling is tested
        def predict_proba(self, df):
            p = np.linspace(0.1, 0.9, len(df))
            return np.c_[1 - p, p]

    class FakeBaseline:
        def predict_proba(self, df):
            return np.full(len(df), 0.5)

    train_df = pd.DataFrame({"train_category": ["Commuter", "Long-distance"] * 4, "late": [0, 1] * 4})
    test_df = pd.DataFrame({
        "train_category": ["Commuter"] * 4 + ["Long-distance"] * 4,
        "late": [0, 1, 0, 1, 0, 0, 0, 0],  # no long-distance arrival late
        "departure_date": ["2026-12-20"] * 8, "train_number": range(8),
    })
    for c in features.FEATURES:
        if c not in test_df:
            test_df[c] = 0
    model, baseline = FakeModel(), FakeBaseline()
    m = evaluate(train_df, test_df, model, baseline, n_boot=20)
    assert m["skipped_categories"] == ["Long-distance"]
    assert list(m["by_category"]) == ["Commuter"]
