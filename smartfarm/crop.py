"""Crop Advisor inference: site features -> ranked crops with expected yield."""
from __future__ import annotations

import math
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from .config import MODELS_DIR, PROCESSED_DIR, SEASONS, SITE_FEATURES
from .geo import climate_normals, season_features, soil

# Production of these crops is reported in bales (170 kg cotton lint, 180 kg jute/mesta)
YIELD_UNIT = {"Cotton(lint)": "bales/ha", "Jute": "bales/ha", "Mesta": "bales/ha"}

TEXTURE = {  # clay %, sand % used when the farmer knows only the soil type
    "Sandy": (10, 70), "Loamy": (20, 40), "Clayey / black soil": (45, 20),
}


@lru_cache(maxsize=1)
def load():
    path = MODELS_DIR / "crop_advisor.joblib"
    if not path.exists():
        raise FileNotFoundError("Crop Advisor not trained. Run: python -m training.build_crop_dataset "
                                "then python -m training.train_crop_advisor")
    return joblib.load(path)


@lru_cache(maxsize=1)
def _districts():
    d = pd.read_csv(PROCESSED_DIR / "districts.csv").dropna(subset=["lat"])
    s = pd.read_csv(PROCESSED_DIR / "crop_stats.csv")
    return d, s


def site_profile(lat: float, lon: float, elevation: float | None) -> dict:
    """Fetch soil + climate normals for a location (cached)."""
    s = soil(lat, lon)
    return {"lat": lat, "lon": lon, "elevation": elevation or 0.0,
            "soil": s, "normals": climate_normals(lat, lon)}


def site_features(profile: dict, season: str, overrides: dict | None = None) -> dict:
    s = profile["soil"] or {}
    f = {"elevation": profile["elevation"], "soil_ph": s.get("phh2o"), "soil_clay": s.get("clay"),
         "soil_sand": s.get("sand"), "soil_soc": s.get("soc"), "soil_nitrogen": s.get("nitrogen")}
    f.update(season_features(profile["normals"], season))
    f.update({k: v for k, v in (overrides or {}).items() if v is not None})
    return f


def recommend(features: dict, season: str, top_k: int = 6) -> pd.DataFrame:
    b = load()
    crops = b["crops"]
    X = pd.DataFrame([features] * len(crops))[SITE_FEATURES]
    X["Season"] = pd.Categorical([season] * len(crops), categories=list(SEASONS))
    X["Crop"] = pd.Categorical(crops, categories=crops)
    out = pd.DataFrame({
        "crop": crops,
        "suitability": b["clf"].predict_proba(X)[:, 1],
        "expected_yield": np.exp(b["reg"].predict(X)),
    })
    out["national_median_yield"] = out["crop"].map(b["national_median_yield"])
    out["yield_vs_national"] = out["expected_yield"] / out["national_median_yield"]
    out["yield_unit"] = out["crop"].map(YIELD_UNIT).fillna("t/ha")
    return out.sort_values("suitability", ascending=False).head(top_k).reset_index(drop=True)


def _haversine(lat1, lon1, lat2, lon2):
    p = math.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * np.arcsin(np.sqrt(a))


def nearby_practice(lat: float, lon: float, season: str, top_k: int = 6) -> tuple[str, float, pd.DataFrame]:
    """What the nearest district historically grew in this season (by area)."""
    d, s = _districts()
    dist_km = _haversine(lat, lon, d["lat"].values, d["lon"].values)
    near = d.iloc[int(np.argmin(dist_km))]
    sub = s[(s.State_Name == near.State_Name) & (s.District_Name == near.District_Name) & (s.Season == season)]
    sub = sub[~sub["Crop"].str.contains(r"(?i)other|total")].nlargest(top_k, "area")
    label = f"{near.District_Name.title()}, {near.State_Name}"
    return label, float(dist_km.min()), sub[["Crop", "area", "yield_median"]]


# Government of India Soil Health Card ratings (kg/ha available nutrient)
_NPK_RATING = {"N": (280, 560), "P": (10, 25), "K": (110, 280)}
_NPK_FIX = {
    "N": "apply urea / well-rotted FYM; grow a legume (moong, chana) in rotation",
    "P": "apply DAP or single super phosphate at sowing; add phosphate-solubilising biofertiliser",
    "K": "apply muriate of potash (MOP); add crop residue / compost",
}


def fertilizer_advice(n=None, p=None, k=None, ph=None) -> list[str]:
    tips = []
    for name, val in (("N", n), ("P", p), ("K", k)):
        if val is None:
            continue
        lo, hi = _NPK_RATING[name]
        if val < lo:
            tips.append(f"**{name} is low** ({val:.0f} kg/ha): {_NPK_FIX[name]}.")
        elif val > hi:
            tips.append(f"**{name} is high** ({val:.0f} kg/ha): reduce {name} fertiliser to save cost.")
        else:
            tips.append(f"{name} is medium ({val:.0f} kg/ha): apply the standard recommended dose.")
    if ph is not None:
        if ph < 5.5:
            tips.append(f"**Soil is acidic** (pH {ph:.1f}): apply agricultural lime 2-4 months before sowing.")
        elif ph > 8.5:
            tips.append(f"**Soil is alkaline/sodic** (pH {ph:.1f}): apply gypsum and organic manure, ensure drainage.")
    return tips
