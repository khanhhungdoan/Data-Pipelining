"""Small geographic helpers."""

from math import asin, cos, radians, sin, sqrt

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points in kilometres."""
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * asin(sqrt(a))


def nearest(lat: float, lon: float, candidates: list[tuple[str, float, float]]) -> tuple[str, float]:
    """Return (id, distance_km) of the closest candidate (id, lat, lon)."""
    best_id, best_km = None, float("inf")
    for cid, clat, clon in candidates:
        d = haversine_km(lat, lon, clat, clon)
        if d < best_km:
            best_id, best_km = cid, d
    if best_id is None:
        raise ValueError("no candidates")
    return best_id, best_km
