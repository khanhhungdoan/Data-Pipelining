"""API tests against the committed model (no database needed)."""

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_reports_model_and_baseline_scores():
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert 0.5 < body["test_roc_auc"] <= 1
    assert 0.5 < body["baseline_test_roc_auc"] <= 1


def test_predict_with_weather_in_request(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    r = client.post("/predict", json={
        "station": "tpe", "scheduled_arrival": "2026-12-22T17:45:00+02:00",
        "train_category": "Long-distance", "train_type": "IC", "trip_minutes": 95,
        "temperature_c": -12, "wind_speed_ms": 8, "precip_mm": 1.2,
    })
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability_late"] <= 1 and 0 <= body["baseline_probability"] <= 1
    assert body["weather_source"] == "request" and body["warnings"] == []


def test_unknown_station_and_missing_inputs_give_warnings_not_errors(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    r = client.post("/predict", json={
        "station": "NOPE", "scheduled_arrival": "2026-12-22T08:00:00",
        "train_category": "Commuter", "train_type": "HL", "commuter_line": "R",
    })
    assert r.status_code == 200
    text = " ".join(r.json()["warnings"])
    assert "not in the training data" in text and "No weather" in text and "trip_minutes" in text


def test_invalid_category_is_rejected():
    r = client.post("/predict", json={"station": "HKI", "scheduled_arrival": "2026-12-22T08:00:00",
                                      "train_category": "Cargo", "train_type": "T"})
    assert r.status_code == 422
