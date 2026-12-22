"""Location services: geocoding (Open-Meteo), soil (ISRIC SoilGrids), climate normals
(NASA POWER) and daily weather history (Open-Meteo archive).

All sources are free and need no key. API responses are cached on disk.
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import date
from functools import lru_cache

import pandas as pd
import requests

from .config import CACHE_DIR, SEASONS, SOIL_DIR

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
SOIL_URL = "https://rest.isric.org/soilgrids/v2.0/properties/query"

POWER_URL = "https://power.larc.nasa.gov/api/temporal/climatology/point"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"

_HEADERS = {"User-Agent": "SmartFarm/0.1 (educational project)"}
# Minimum seconds between uncached calls per host (SoilGrids fair-use: 5 req/min)
_MIN_INTERVAL = {"rest.isric.org": 12.5, "power.larc.nasa.gov": 1.0, "nominatim.openstreetmap.org": 1.1}
_last_call: dict[str, float] = {}


def _throttle(url: str):
    host = url.split("/")[2]
    wait = _MIN_INTERVAL.get(host, 0) - (time.time() - _last_call.get(host, 0))
    if wait > 0:
        time.sleep(wait)
    _last_call[host] = time.time()


def cached_get(url: str, params: dict, ttl_hours: float = 24 * 30, retries: int = 3) -> dict:
    """GET a JSON endpoint with a simple on-disk cache, per-host throttling and retry/backoff."""
    key = hashlib.sha1((url + json.dumps(params, sort_keys=True)).encode()).hexdigest()
    path = CACHE_DIR / f"{key}.json"
    if path.exists() and (time.time() - path.stat().st_mtime) < ttl_hours * 3600:
        return json.loads(path.read_text())

    last_err: Exception | None = None
    for attempt in range(retries):
        _throttle(url)
        try:
            r = requests.get(url, params=params, headers=_HEADERS, timeout=60)
            if r.status_code == 429:  # rate-limited
                time.sleep(12 * (attempt + 1))
                continue
            r.raise_for_status()
            data = r.json()
            path.write_text(json.dumps(data))
            return data
        except (requests.RequestException, ValueError) as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Request to {url} failed: {last_err}")


# ---------------------------------------------------------------- geocoding
def geocode(name: str, count: int = 5) -> list[dict]:
    data = cached_get(GEOCODE_URL, {"name": name, "count": count, "language": "en"})
    out = []
    for r in data.get("results", []) or []:
        label = ", ".join(x for x in (r.get("name"), r.get("admin2"), r.get("admin1"), r.get("country")) if x)
        out.append({"label": label, "lat": r["latitude"], "lon": r["longitude"],
                    "elevation": r.get("elevation")})
    return out


# ---------------------------------------------------------------- soil
_SOIL_PROPS = ["phh2o", "nitrogen", "soc", "clay", "sand", "silt"]


def _soil_query(lat: float, lon: float) -> dict:
    params = {"lat": round(lat, 4), "lon": round(lon, 4), "property": _SOIL_PROPS,
              "depth": "0-5cm", "value": "mean"}
    data = cached_get(SOIL_URL, params, ttl_hours=24 * 365)
    vals = {}
    for layer in data["properties"]["layers"]:
        raw = layer["depths"][0]["values"]["mean"]
        factor = layer["unit_measure"]["d_factor"]
        vals[layer["name"]] = None if raw is None else raw / factor
    return vals


# All-India SoilGrids rasters (0-5 cm, ~2.75 km grid) downloaded once via ISRIC WCS:
# see training/download_soil_maps.py. Values stored as SoilGrids integers -> divide by factor.
INDIA_BBOX = (68.0, 98.0, 6.0, 37.0)  # lon_min, lon_max, lat_min, lat_max
_RASTER_PROPS = {"phh2o": 10, "clay": 10, "sand": 10, "soc": 10, "nitrogen": 100}


@lru_cache(maxsize=1)
def _soil_rasters():
    import numpy as np
    from PIL import Image
    paths = {p: SOIL_DIR / f"india_{p}.tif" for p in _RASTER_PROPS}
    if not all(p.exists() for p in paths.values()):
        return None
    return {p: np.array(Image.open(path)) for p, path in paths.items()}


def _soil_from_rasters(lat: float, lon: float) -> dict | None:
    import numpy as np
    r = _soil_rasters()
    lo0, lo1, la0, la1 = INDIA_BBOX
    if r is None or not (lo0 <= lon < lo1 and la0 <= lat < la1):
        return None
    ph = r["phh2o"]
    h, w = ph.shape
    i, j = int((la1 - lat) / (la1 - la0) * h), int((lon - lo0) / (lo1 - lo0) * w)
    # Built-up land and water have no data: use the median of nearby valid cells (~5 km, then ~16 km)
    for rad in (2, 6):
        win = (slice(max(i - rad, 0), i + rad + 1), slice(max(j - rad, 0), j + rad + 1))
        mask = ph[win] > 0
        if mask.any():
            out = {p: float(np.median(r[p][win][mask])) / f for p, f in _RASTER_PROPS.items()}
            out["sampled_at"] = (round(lat, 3), round(lon, 3))
            return out
    return None


def soil(lat: float, lon: float) -> dict | None:
    """Topsoil properties: pH, clay %, sand %, organic carbon g/kg, total nitrogen g/kg.

    Uses the local all-India maps when available; elsewhere queries the SoilGrids API, trying
    nearby points because built-up and water pixels are empty."""
    v = _soil_from_rasters(lat, lon)
    if v is not None:
        return v
    offsets = [(0.05, 0.05), (0, 0), (-0.05, -0.05), (0.1, -0.1)]
    for dlat, dlon in offsets:
        try:
            v = _soil_query(lat + dlat, lon + dlon)
        except RuntimeError:
            continue
        if v.get("phh2o") is not None:
            v["sampled_at"] = (round(lat + dlat, 3), round(lon + dlon, 3))
            return v
    return None



# ---------------------------------------------------------------- climate
def daily_history(lat: float, lon: float, start: date, end: date, variables: list[str]) -> pd.DataFrame:
    params = {"latitude": round(lat, 3), "longitude": round(lon, 3),
              "start_date": start.isoformat(), "end_date": end.isoformat(),
              "daily": ",".join(variables), "timezone": "auto"}
    data = cached_get(ARCHIVE_URL, params, ttl_hours=24 * 7)
    df = pd.DataFrame(data["daily"])
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")


_MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
_DAYS = [31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
_POWER_PARAMS = ["T2M", "T2M_MAX", "T2M_MIN", "PRECTOTCORR", "RH2M"]


def climate_normals(lat: float, lon: float) -> dict:
    """Monthly climate normals (2001-2025) from NASA POWER: {param: [12 monthly values]}."""
    params = {"parameters": ",".join(_POWER_PARAMS), "community": "AG",
              "latitude": round(lat, 2), "longitude": round(lon, 2), "format": "JSON"}
    p = cached_get(POWER_URL, params, ttl_hours=24 * 365)["properties"]["parameter"]
    return {k: [p[k][m] for m in _MONTHS] for k in _POWER_PARAMS}


def season_features(normals: dict, season: str) -> dict:
    """Aggregate monthly normals over a cropping season, plus annual context."""
    idx = [m - 1 for m in SEASONS[season]]
    mean = lambda k: sum(normals[k][i] for i in idx) / len(idx)  # noqa: E731
    rain = normals["PRECTOTCORR"]  # mm/day
    return {
        "season_temp": mean("T2M"),
        "season_tmax": mean("T2M_MAX"),
        "season_tmin": mean("T2M_MIN"),
        "season_rh": mean("RH2M"),
        "season_rain_mm": sum(rain[i] * _DAYS[i] for i in idx),
        "annual_rain_mm": sum(r * d for r, d in zip(rain, _DAYS)),
        "annual_temp": sum(normals["T2M"]) / 12,
        "temp_range": max(normals["T2M"]) - min(normals["T2M"]),
    }
