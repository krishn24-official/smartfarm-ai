"""Location-specific 7-day weather forecasting with gradient boosting.

For any location we pull ~10 years of daily history (Open-Meteo archive, ERA5-based),
build lag/rolling/seasonal features, and train *direct* multi-horizon models:
  - regression:      max temp, min temp (deg C) for day +1 ... +7
  - classification:  probability of rain (> 1 mm) for day +1 ... +7

Each model is scored on the most recent year (never seen in training) against two
baselines: persistence ("tomorrow = today") and climatology (day-of-year average).
"""
from __future__ import annotations

from datetime import date, timedelta

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score
from xgboost import XGBClassifier, XGBRegressor

from .config import MODELS_DIR
from .geo import FORECAST_URL, cached_get, daily_history

VARS = ["temperature_2m_max", "temperature_2m_min", "precipitation_sum",
        "relative_humidity_2m_mean", "wind_speed_10m_max", "pressure_msl_mean"]
SHORT = {"temperature_2m_max": "tmax", "temperature_2m_min": "tmin", "precipitation_sum": "rain",
         "relative_humidity_2m_mean": "rh", "wind_speed_10m_max": "wind", "pressure_msl_mean": "pmsl"}
HORIZONS = range(1, 8)
RAIN_MM = 1.0
WEATHER_DIR = MODELS_DIR / "weather"
WEATHER_DIR.mkdir(exist_ok=True)


# ------------------------------------------------------------------ data
def load_history(lat: float, lon: float, years: int = 10) -> pd.DataFrame:
    end = date.today() - timedelta(days=1)
    df = daily_history(lat, lon, date(end.year - years, 1, 1), end, VARS).rename(columns=SHORT)
    return df.interpolate(limit=3).dropna()


def official_forecast(lat: float, lon: float) -> pd.DataFrame:
    """Open-Meteo's numerical weather prediction, shown alongside ours for comparison."""
    params = {"latitude": round(lat, 3), "longitude": round(lon, 3), "timezone": "auto",
              "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max",
              "forecast_days": 8}
    d = cached_get(FORECAST_URL, params, ttl_hours=3)["daily"]
    df = pd.DataFrame(d)
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    for col in df.columns:
        for lag in range(7):
            f[f"{col}_lag{lag}"] = df[col].shift(lag)
    for col in ("tmax", "tmin", "rh", "pmsl"):
        f[f"{col}_mean7"] = df[col].rolling(7).mean()
        f[f"{col}_mean30"] = df[col].rolling(30).mean()
    f["rain_sum7"] = df["rain"].rolling(7).sum()
    f["rain_sum30"] = df["rain"].rolling(30).sum()
    f["rain_days7"] = (df["rain"] > RAIN_MM).rolling(7).sum()
    f["pmsl_trend3"] = df["pmsl"] - df["pmsl"].shift(3)
    doy = df.index.dayofyear
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return f


def _targets(df: pd.DataFrame, h: int) -> pd.DataFrame:
    return pd.DataFrame({
        "tmax": df["tmax"].shift(-h),
        "tmin": df["tmin"].shift(-h),
        "rain": (df["rain"].shift(-h) > RAIN_MM).astype(float).where(df["rain"].shift(-h).notna()),
    })


# ------------------------------------------------------------------ training
def _reg():
    return XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.7, min_child_weight=5, n_jobs=-1, random_state=0)


def _clf():
    return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.7, n_jobs=-1, random_state=0, eval_metric="logloss")


def train(lat: float, lon: float, test_days: int = 365) -> dict:
    df = load_history(lat, lon)
    X_all = make_features(df)
    models, metrics = {}, []

    for h in HORIZONS:
        Y = _targets(df, h)
        data = X_all.join(Y).dropna()
        split = data.index[-test_days]
        tr, te = data[data.index < split], data[data.index >= split]
        Xtr, Xte = tr[X_all.columns], te[X_all.columns]

        train_hist = df[df.index < split]
        clim = train_hist.groupby(train_hist.index.dayofyear).mean()
        clim_rain = (train_hist["rain"] > RAIN_MM).groupby(train_hist.index.dayofyear).mean()
        target_doy = np.minimum((te.index + pd.Timedelta(days=h)).dayofyear, 365)

        row = {"horizon": h}
        for t in ("tmax", "tmin"):
            # learn the *change* from today's value, so persistence is the starting point
            m = _reg().fit(Xtr, tr[t] - tr[f"{t}_lag0"])
            row[f"{t}_mae"] = mean_absolute_error(te[t], m.predict(Xte) + te[f"{t}_lag0"])
            row[f"{t}_mae_persistence"] = mean_absolute_error(te[t], te[f"{t}_lag0"])
            row[f"{t}_mae_climatology"] = mean_absolute_error(te[t], clim.loc[target_doy, t].values)

        m = _clf().fit(Xtr, tr["rain"])
        p = m.predict_proba(Xte)[:, 1]
        row["rain_brier"] = brier_score_loss(te["rain"], p)
        row["rain_brier_climatology"] = brier_score_loss(te["rain"], clim_rain.loc[target_doy].values)
        row["rain_auc"] = roc_auc_score(te["rain"], p) if te["rain"].nunique() > 1 else float("nan")
        metrics.append(row)

        # refit on everything for deployment
        full = data
        for t in ("tmax", "tmin"):
            models[(t, h)] = _reg().fit(full[X_all.columns], full[t] - full[f"{t}_lag0"])
        models[("rain", h)] = _clf().fit(full[X_all.columns], full["rain"])

    bundle = {"models": models, "features": list(X_all.columns), "metrics": pd.DataFrame(metrics),
              "trained_on": date.today().isoformat(), "lat": lat, "lon": lon,
              "rain_rate": float((df["rain"] > RAIN_MM).mean())}
    joblib.dump(bundle, _path(lat, lon))
    return bundle


def _path(lat: float, lon: float):
    return WEATHER_DIR / f"wx_{lat:.1f}_{lon:.1f}.joblib"


def get_model(lat: float, lon: float, max_age_days: int = 30) -> dict:
    p = _path(lat, lon)
    if p.exists():
        b = joblib.load(p)
        if (date.today() - date.fromisoformat(b["trained_on"])).days <= max_age_days:
            return b
    return train(lat, lon)


# ------------------------------------------------------------------ forecast
def forecast(lat: float, lon: float) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (our 7-day forecast, recent observed history, model bundle)."""
    bundle = get_model(lat, lon)
    df = load_history(lat, lon, years=1)
    X = make_features(df)[bundle["features"]].dropna().iloc[[-1]]
    last_day = X.index[-1]
    rows = []
    for h in HORIZONS:
        m = bundle["models"]
        rows.append({
            "date": last_day + pd.Timedelta(days=h),
            "tmax": float(m[("tmax", h)].predict(X)[0] + X["tmax_lag0"].iloc[0]),
            "tmin": float(m[("tmin", h)].predict(X)[0] + X["tmin_lag0"].iloc[0]),
            "rain_prob": float(m[("rain", h)].predict_proba(X)[0, 1]),
        })
    return pd.DataFrame(rows).set_index("date"), df.tail(21), bundle


def farm_advice(fc: pd.DataFrame) -> list[str]:
    """Turn the forecast into plain-language farm actions."""
    tips = []
    wet = fc[fc["rain_prob"] >= 0.6]
    dry_run = (fc["rain_prob"] < 0.3).sum()
    if len(wet):
        days = ", ".join(d.strftime("%a %d") for d in wet.index)
        tips.append(f"Rain likely on {days}: postpone pesticide/fertilizer spraying and harvesting on those days.")
    if dry_run >= 5:
        tips.append("Mostly dry week ahead: plan irrigation, good window for spraying and harvest.")
    if (fc["tmax"] >= 38).any():
        tips.append("Heat stress risk (>=38 deg C): irrigate in early morning/evening, mulch to retain moisture.")
    if (fc["tmin"] <= 4).any():
        tips.append("Frost risk (<=4 deg C at night): light irrigation in the evening and cover sensitive seedlings.")
    if not tips:
        tips.append("No extreme weather expected this week.")
    return tips
