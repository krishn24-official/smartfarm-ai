"""Project-wide paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SOIL_DIR = RAW_DIR / "soil"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
CACHE_DIR = ROOT / ".cache"
REPORTS_DIR = ROOT / "reports"

for _d in (PROCESSED_DIR, MODELS_DIR, CACHE_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Indian cropping seasons -> calendar months
SEASONS = {
    "Kharif": [6, 7, 8, 9, 10],
    "Rabi": [11, 12, 1, 2, 3],
    "Zaid": [3, 4, 5, 6],
    "Whole Year": list(range(1, 13)),
}
SEASON_LABELS = {
    "Kharif": "Kharif (Jun-Oct, monsoon)",
    "Rabi": "Rabi (Nov-Mar, winter)",
    "Zaid": "Zaid (Mar-Jun, summer)",
    "Whole Year": "Whole year / perennial",
}
# Seasons as written in the Government of India crop statistics -> our seasons
GOV_SEASON_MAP = {"Kharif": "Kharif", "Autumn": "Kharif", "Rabi": "Rabi", "Winter": "Rabi",
                  "Summer": "Zaid", "Whole Year": "Whole Year"}

SOIL_FEATURES = ["soil_ph", "soil_clay", "soil_sand", "soil_soc", "soil_nitrogen"]
CLIMATE_FEATURES = ["season_temp", "season_tmax", "season_tmin", "season_rh", "season_rain_mm",
                    "annual_rain_mm", "annual_temp", "temp_range"]
SITE_FEATURES = SOIL_FEATURES + CLIMATE_FEATURES + ["elevation"]
