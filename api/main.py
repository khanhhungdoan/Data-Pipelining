"""Delay prediction API.

Run locally:  uvicorn api.main:app --reload
Docs:         http://localhost:8000/docs
"""

import os
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

import psycopg
from fastapi import FastAPI, HTTPException, Request
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field, model_validator

from ml.features import WEATHER_MAX_AGE_HOURS
from ml.predict import build_row, known_categories, load_bundle, lookup_weather, predict


@asynccontextmanager
async def lifespan(app: FastAPI):
    # One small pool for the whole process instead of a new connection per request.
    # open=False + lazy open: the API still starts if the database is down; only
    # requests that need the weather lookup fail.
    url = os.environ.get("DATABASE_URL")
    app.state.pool = ConnectionPool(url, min_size=0, max_size=4, open=False,
                                    kwargs={"connect_timeout": 10}) if url else None
    if app.state.pool:
        app.state.pool.open(wait=False)
    yield
    if app.state.pool:
        app.state.pool.close()


app = FastAPI(
    title="Finnish train delay prediction",
    description="Chance that a passenger train arrives 3+ minutes late, from timetable and weather "
                "information available one hour before the scheduled arrival.",
    version="2.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    """Every model input is required, as it was in training. The model never saw a
    missing trip_minutes or a commuter train without a line, so it would silently
    give a different answer for those."""

    station: str = Field(examples=["TPE"], description="Digitraffic station short code")
    scheduled_arrival: datetime = Field(
        examples=["2026-12-22T17:45:00+02:00"],
        description="Scheduled arrival time. Without a timezone it is read as Finnish time.")
    train_category: Literal["Commuter", "Long-distance"]
    train_type: str = Field(examples=["IC"], description="e.g. IC, S, PYO, HDM for long-distance; HL for commuter")
    commuter_line: str | None = Field(
        default=None, examples=[None], description="Required for commuter trains (e.g. 'R', 'Z'); null otherwise")
    trip_minutes: float = Field(
        ge=0, examples=[95],
        description="Minutes from the train's first scheduled stop to this arrival (from the timetable)")
    temperature_c: float | None = Field(
        default=None, description="Optional weather override. Give temperature and wind together; "
                                  "otherwise the API looks the weather up in the database.")
    wind_speed_ms: float | None = None
    precip_mm: float | None = Field(default=None, description="May be null: not all weather stations measure it")

    @model_validator(mode="after")
    def check_combinations(self):
        if self.train_category == "Commuter" and not self.commuter_line:
            raise ValueError("commuter_line is required for commuter trains")
        if self.train_category == "Long-distance" and self.commuter_line:
            raise ValueError("commuter_line must be null for long-distance trains")
        given = [v is not None for v in (self.temperature_c, self.wind_speed_ms)]
        if any(given) and not all(given):
            raise ValueError("give both temperature_c and wind_speed_ms, or neither")
        if self.precip_mm is not None and not any(given):
            raise ValueError("precip_mm can only be given together with temperature_c and wind_speed_ms")
        return self


@app.get("/health")
def health():
    info = load_bundle()["info"]
    by_cat = info["metrics"]["by_category"]
    return {
        "status": "ok",
        "model_trained_at": info["trained_at"],
        "train_period": info["train_period"],
        "test_period": info["test_period"],
        "test_roc_auc_by_category": {
            c: {"model": m["model"]["roc_auc"], "baseline": m["baseline_historical_rate"]["roc_auc"]}
            for c, m in by_cat.items()
        },
    }


@app.post("/predict")
def predict_endpoint(req: PredictRequest, request: Request):
    bundle = load_bundle()
    warnings = []
    station = req.station.strip().upper()
    if station not in known_categories(bundle)["station"]:
        warnings.append(f"Station {station} was not in the training data; the prediction is a rough average.")

    if req.temperature_c is not None:
        weather = {"temperature_c": req.temperature_c, "wind_speed_ms": req.wind_speed_ms,
                   "precip_mm": req.precip_mm}
        weather_source = "request"
    else:
        pool = request.app.state.pool
        if pool is None:
            raise HTTPException(503, "No weather database configured: send temperature_c and wind_speed_ms.")
        try:
            with pool.connection(timeout=15) as conn:
                weather = lookup_weather(conn, station, req.scheduled_arrival)
        except (psycopg.OperationalError, TimeoutError) as e:
            raise HTTPException(503, "Weather database unreachable, so no prediction was made.") from e
        if weather is None:
            raise HTTPException(
                422, f"No weather observation for {station} in the {WEATHER_MAX_AGE_HOURS} hours before "
                     "the target hour. The model only predicts up to a few hours ahead, or send the "
                     "weather yourself.")
        weather_source = "database"

    row = build_row(station, req.train_category, req.train_type, req.commuter_line,
                    req.scheduled_arrival, req.trip_minutes, weather)
    return {**predict(bundle, row), "weather_source": weather_source, "weather": weather,
            "warnings": warnings}
