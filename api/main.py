"""Delay prediction API.

Run locally:  uvicorn api.main:app --reload
Docs:         http://localhost:8000/docs
"""

import os
from datetime import datetime
from typing import Literal

import psycopg
from fastapi import FastAPI
from pydantic import BaseModel, Field

from ml.predict import build_row, known_categories, load_bundle, lookup_weather, predict

app = FastAPI(
    title="Finnish train delay prediction",
    description="Chance that a passenger train arrives 3+ minutes late, from timetable and weather "
                "information available one hour before the scheduled arrival.",
    version="1.0",
)


class PredictRequest(BaseModel):
    station: str = Field(examples=["TPE"], description="Digitraffic station short code")
    scheduled_arrival: datetime = Field(
        examples=["2026-12-22T17:45:00+02:00"],
        description="Scheduled arrival time. Without a timezone it is read as Finnish time.")
    train_category: Literal["Commuter", "Long-distance"]
    train_type: str = Field(examples=["IC"], description="e.g. IC, S, PYO, HDM for long-distance; HL for commuter")
    commuter_line: str | None = Field(default=None, examples=[None], description="e.g. 'R', 'Z'; null for long-distance")
    trip_minutes: float | None = Field(
        default=None, ge=0, examples=[95],
        description="Minutes from the train's first scheduled stop to this arrival (from the timetable)")
    temperature_c: float | None = Field(default=None, description="Optional: override the weather lookup")
    wind_speed_ms: float | None = None
    precip_mm: float | None = None


@app.get("/health")
def health():
    info = load_bundle()["info"]
    return {
        "status": "ok",
        "model_trained_at": info["trained_at"],
        "train_period": info["train_period"],
        "test_period": info["test_period"],
        "test_roc_auc": info["metrics"]["model"]["roc_auc"],
        "baseline_test_roc_auc": info["metrics"]["baseline_historical_rate"]["roc_auc"],
    }


@app.post("/predict")
def predict_endpoint(req: PredictRequest):
    bundle = load_bundle()
    warnings = []
    station = req.station.strip().upper()
    if station not in known_categories(bundle)["station"]:
        warnings.append(f"Station {station} was not in the training data; the prediction is a rough average.")

    weather, weather_source = None, "none"
    if any(v is not None for v in (req.temperature_c, req.wind_speed_ms, req.precip_mm)):
        weather = {"temperature_c": req.temperature_c, "wind_speed_ms": req.wind_speed_ms,
                   "precip_mm": req.precip_mm}
        weather_source = "request"
    elif os.environ.get("DATABASE_URL"):
        try:
            with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=10) as conn:
                weather = lookup_weather(conn, station, req.scheduled_arrival)
            weather_source = "database" if weather else "none"
        except psycopg.OperationalError:
            warnings.append("Weather database unreachable; predicted without weather.")
    if weather is None:
        warnings.append("No weather data used.")
    elif weather_source == "database" and not weather["exact_hour"]:
        warnings.append("Used the latest available weather, not the exact hour (arrival is in the future).")

    row = build_row(station, req.train_category, req.train_type, req.commuter_line,
                    req.scheduled_arrival, req.trip_minutes, weather)
    if req.trip_minutes is None:
        warnings.append("trip_minutes not given; the model treats it as unknown.")
    return {
        **predict(bundle, row),
        "weather_source": weather_source,
        "weather": weather,
        "warnings": warnings,
    }
