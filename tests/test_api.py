"""API tests against the committed model."""

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from api.main import app
from pipeline.db import migrate

LONG = {"station": "tpe", "scheduled_arrival": "2026-12-22T17:45:00+02:00",
        "train_category": "Long-distance", "train_type": "IC", "trip_minutes": 95}
WEATHER = {"temperature_c": -12, "wind_speed_ms": 8, "precip_mm": 1.2}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with TestClient(app) as c:  # "with" runs the startup code (connection pool)
        yield c


def test_health_reports_scores_per_category(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    for cat in ["Commuter", "Long-distance"]:
        s = body["test_roc_auc_by_category"][cat]
        assert 0.5 < s["model"] <= 1 and 0.5 < s["baseline"] <= 1


def test_predict_with_weather_in_request(client):
    r = client.post("/predict", json=LONG | WEATHER)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability_late"] <= 1 and 0 <= body["baseline_probability"] <= 1
    assert body["weather_source"] == "request" and body["warnings"] == []


def test_precipitation_may_be_missing_as_in_training(client):
    r = client.post("/predict", json=LONG | {"temperature_c": -12, "wind_speed_ms": 8})
    assert r.status_code == 200


def test_unknown_station_gives_a_warning(client):
    r = client.post("/predict", json=LONG | WEATHER | {"station": "NOPE"})
    assert r.status_code == 200
    assert "not in the training data" in r.json()["warnings"][0]


@pytest.mark.parametrize("change, message", [
    ({"train_category": "Cargo"}, "Commuter"),
    ({"train_category": "Commuter", "train_type": "HL"}, "commuter_line is required"),
    ({"commuter_line": "R"}, "must be null for long-distance"),
    ({"trip_minutes": None}, "trip_minutes"),
    ({"temperature_c": -5, "wind_speed_ms": None, "precip_mm": None}, "both temperature_c and wind_speed_ms"),
    ({"temperature_c": None, "wind_speed_ms": None, "precip_mm": 0.5}, "precip_mm can only"),
])
def test_inputs_the_model_never_saw_are_rejected(client, change, message):
    body = LONG | WEATHER | change
    body = {k: v for k, v in body.items() if v is not None}
    r = client.post("/predict", json=body)
    assert r.status_code == 422
    assert message in r.text


def test_no_weather_and_no_database_is_an_error_not_a_guess(client):
    r = client.post("/predict", json=LONG)
    assert r.status_code == 503
    assert "No weather database" in r.json()["detail"]


def test_weather_is_looked_up_with_a_pooled_connection(db_conn, monkeypatch):
    migrate(db_conn)
    ws = "61.49911,23.76208"
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    db_conn.execute("INSERT INTO weather_stations VALUES (%s, 61.5, 23.76)", (ws,))
    db_conn.execute("INSERT INTO train_stations VALUES ('TPE', 'Tampere', 61.5, 23.77, true, %s, 0.5)", (ws,))
    db_conn.execute("INSERT INTO weather_observations (station_id, obs_time, temperature_c, wind_speed_ms, "
                    "precip_mm) VALUES (%s, %s, -7, 4, 0)", (ws, now - timedelta(hours=1)))
    info = db_conn.info
    monkeypatch.setenv("DATABASE_URL", f"postgresql://{info.user}:{info.password or ''}@{info.host}:"
                                       f"{info.port}/{info.dbname}?options=-csearch_path%3Dtest_pipeline")
    with TestClient(app) as c:
        arrival = (now + timedelta(minutes=90)).isoformat()
        ok = c.post("/predict", json=LONG | {"scheduled_arrival": arrival})
        assert ok.status_code == 200, ok.text
        assert ok.json()["weather_source"] == "database" and ok.json()["weather"]["temperature_c"] == -7
        far = c.post("/predict", json=LONG | {"scheduled_arrival": (now + timedelta(days=2)).isoformat()})
        assert far.status_code == 422 and "No weather observation" in far.json()["detail"]
