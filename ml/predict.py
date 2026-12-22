"""Use the trained model for a single arrival (shared by the API and the dashboard)."""

from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import pandas as pd

from ml.features import FEATURES, LATE_THRESHOLD_MIN, WEATHER_MAX_AGE_HOURS

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "delay_model.joblib"
FINLAND = ZoneInfo("Europe/Helsinki")


@lru_cache(maxsize=1)
def load_bundle(path: str = str(MODEL_PATH)) -> dict:
    return joblib.load(path)


def known_categories(bundle: dict) -> dict[str, list[str]]:
    """Category values the model saw in training, e.g. which train types exist."""
    enc = bundle["model"].named_steps["encode"].named_transformers_["cat"]
    names = enc.feature_names_in_
    return {n: [str(c) for c in cats if c is not None and c == c] for n, cats in zip(names, enc.categories_)}


def weather_hour(scheduled_arrival: datetime) -> datetime:
    """The hourly weather value used for an arrival: the hour ending >= 1 h before it."""
    t = scheduled_arrival.astimezone(timezone.utc) - timedelta(hours=1)
    return t.replace(minute=0, second=0, microsecond=0)


def lookup_weather(conn, station: str, scheduled_arrival: datetime) -> dict | None:
    """Weather at the station's nearest FMI station, by the same rule as training.

    The latest hourly observation at or before weather_hour(arrival), at most
    WEATHER_MAX_AGE_HOURS older (ml.features.REFRESH_SQL does the same). Returns
    None when there is none, for example for an arrival more than a few hours ahead.
    """
    target = weather_hour(scheduled_arrival)
    row = conn.execute(
        """
        SELECT w.obs_time, w.temperature_c, w.wind_speed_ms, w.precip_mm, ts.weather_distance_km
        FROM train_stations ts
        JOIN weather_observations w ON w.station_id = ts.weather_station_id
        WHERE ts.station = %s AND w.obs_time <= %s AND w.obs_time > %s
        ORDER BY w.obs_time DESC LIMIT 1
        """,
        (station, target, target - timedelta(hours=WEATHER_MAX_AGE_HOURS)),
    ).fetchone()
    if row is None:
        return None
    obs_time, temp, wind, precip, km = row
    return {
        "obs_time": obs_time.isoformat(),
        "exact_hour": obs_time == target,
        "temperature_c": temp,
        "wind_speed_ms": wind,
        "precip_mm": precip,
        "weather_station_distance_km": km,
    }


def build_row(station: str, train_category: str, train_type: str, commuter_line: str | None,
              scheduled_arrival: datetime, trip_minutes: float, weather: dict) -> pd.DataFrame:
    """One model input row. Every input is required, as in training; inside the
    weather dict a value may be None when the weather station doesn't measure it
    (wind is missing for about 8% of training rows, precipitation for about 4%)."""
    if scheduled_arrival.tzinfo is None:
        scheduled_arrival = scheduled_arrival.replace(tzinfo=FINLAND)  # naive = Finnish time
    local = scheduled_arrival.astimezone(FINLAND)
    row = {
        "station": station,
        "train_category": train_category,
        "train_type": train_type,
        "commuter_line": commuter_line or "none",
        "hour": local.hour,
        "weekday": local.isoweekday(),
        "trip_minutes": float(trip_minutes),
        "temperature_c": weather.get("temperature_c"),
        "wind_speed_ms": weather.get("wind_speed_ms"),
        "precip_mm": weather.get("precip_mm"),
    }
    df = pd.DataFrame([row])[FEATURES]
    for c in ["trip_minutes", "temperature_c", "wind_speed_ms", "precip_mm"]:
        df[c] = df[c].astype(float)
    return df


def predict(bundle: dict, row: pd.DataFrame) -> dict:
    return {
        "probability_late": round(float(bundle["model"].predict_proba(row)[0, 1]), 4),
        "baseline_probability": round(float(bundle["baseline"].predict_proba(row)[0]), 4),
        "late_threshold_minutes": LATE_THRESHOLD_MIN,
    }
