"""Build the district-level agro-climatic dataset for the Crop Advisor.

Joins Government of India "Crop Production in India" statistics (district x season x crop,
1997-2015, data.gov.in) with, for every district:
  * coordinates + elevation   (OpenStreetMap Nominatim district centre; Open-Meteo fallback)
  * monthly climate normals   (NASA POWER, 2001-2025)
  * topsoil properties        (ISRIC SoilGrids 250 m)

Usage:  python -m training.build_crop_dataset
Output: data/processed/districts.csv  (one row per district: location, soil, climate normals)
        data/processed/crop_stats.csv (district x season x crop: mean area, median yield)

Every API call is cached on disk, so the script can be stopped and restarted. Soil comes from the
local all-India maps (python -m training.download_soil_maps). First run: ~20 minutes, limited by
Nominatim's 1 request/second policy.
"""
import difflib
import json
import re
import sys

import pandas as pd

from smartfarm.config import GOV_SEASON_MAP, PROCESSED_DIR, RAW_DIR
from smartfarm.geo import ELEVATION_URL, GEOCODE_URL, NOMINATIM_URL, cached_get, climate_normals, soil

STATE_ALIASES = {"orissa": "odisha", "pondicherry": "puducherry", "uttaranchal": "uttarakhand",
                 "andaman and nicobar islands": "andaman and nicobar", "dadra and nagar haveli":
                 "dadra and nagar haveli and daman and diu"}
DROP_WORDS = r"\b(rural|urban|north|south|east|west|central|district|dist)\b"


def _norm(s: str) -> str:
    s = re.sub(r"[^a-z ]", " ", str(s).lower()).strip()
    return re.sub(r"\s+", " ", STATE_ALIASES.get(s, s))


def _sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _norm(a), _norm(b)).ratio()


RENAMED = {"GURGAON": "Gurugram", "MEWAT": "Nuh", "ALLAHABAD": "Prayagraj",
           "FAIZABAD": "Ayodhya", "SABAR KANTHA": "Sabarkantha", "BANAS KANTHA": "Banaskantha",
           "PANCH MAHALS": "Panchmahal", "24 PARAGANAS NORTH": "North 24 Parganas",
           "24 PARAGANAS SOUTH": "South 24 Parganas", "DINAJPUR DAKSHIN": "Dakshin Dinajpur",
           "DINAJPUR UTTAR": "Uttar Dinajpur", "MEDINIPUR EAST": "Purba Medinipur",
           "MEDINIPUR WEST": "Paschim Medinipur", "KACHCHH": "Kutch", "GULBARGA": "Kalaburagi",
           ("Maharashtra", "AURANGABAD"): "Chhatrapati Sambhajinagar", "VISAKHAPATANAM": "Visakhapatnam",
           "FIROZEPUR": "Firozpur", "PURBI CHAMPARAN": "East Champaran", "KAIMUR (BHABUA)": "Kaimur",
           "EAST SINGHBUM": "East Singhbhum", "DAKSHIN KANNAD": "Dakshina Kannada",
           "KUSHI NAGAR": "Kushinagar", "SANT KABEER NAGAR": "Sant Kabir Nagar",
           "NABARANGPUR": "Nabarangpur", "KAMRUP METRO": "Kamrup Metropolitan", "GARIYABAND": "Gariaband",
           "SEPAHIJALA": "Sipahijala", "EAST DISTRICT": "East Sikkim", "NORTH DISTRICT": "North Sikkim",
           "SOUTH DISTRICT": "South Sikkim", "WEST DISTRICT": "West Sikkim", "SOUTH ANDAMANS": "South Andaman",
           "DADRA AND NAGAR HAVELI": "Dadra and Nagar Haveli", "KURUNG KUMEY": "Kurung Kumey",
           "UDAM SINGH NAGAR": "Udham Singh Nagar", "RUDRA PRAYAG": "Rudraprayag", "UTTAR KASHI": "Uttarkashi"}


def _elevation(lat: float, lon: float) -> float | None:
    d = cached_get(ELEVATION_URL, {"latitude": round(lat, 4), "longitude": round(lon, 4)},
                   ttl_hours=24 * 365)
    return (d.get("elevation") or [None])[0]


def geocode_nominatim(district: str, state: str) -> dict | None:
    """OpenStreetMap district boundary -> its centre point (best for district-level data)."""
    name = RENAMED.get((state, district), RENAMED.get(district, district.title()))
    for q in (f"{name} district, {state}, India", f"{name}, {state}, India"):
        res = cached_get(NOMINATIM_URL, {"q": q, "format": "json", "limit": 5, "countrycodes": "in"},
                         ttl_hours=24 * 365)
        for r in res:
            if _sim(r.get("display_name", "").split(",")[0].replace(" District", ""), name) < 0.6:
                continue
            if _norm(state) not in _norm(r.get("display_name", "")) and _sim(
                    r.get("display_name", "").split(",")[-2], state) < 0.8:
                continue
            lat, lon = float(r["lat"]), float(r["lon"])
            return {"lat": lat, "lon": lon, "elevation": _elevation(lat, lon),
                    "geo_label": "OSM: " + r["display_name"][:80]}
    return None


def geocode_district(district: str, state: str) -> dict | None:
    g = geocode_nominatim(district, state)
    if g:
        return g
    # Fallback: Open-Meteo town gazetteer, accepting only close name matches in the right state
    queries = [district.title(), re.sub(DROP_WORDS, "", district.lower()).strip().title()]
    if " " in queries[1]:
        queries.append(max(queries[1].split(), key=len))
    # common transliteration variants: Thiruvallur/Tiruvallur, Kancheepuram/Kanchipuram
    queries += [re.sub(r"^Th", "T", queries[0]), queries[0].replace("ee", "i").replace("oo", "u")]
    best, best_score = None, 0.0
    for q in dict.fromkeys(queries):
        if len(q) < 3:
            continue
        res = cached_get(GEOCODE_URL, {"name": q, "count": 20, "language": "en", "countryCode": "IN"},
                         ttl_hours=24 * 365).get("results") or []
        for r in res:
            state_ok = _sim(r.get("admin1", ""), state) > 0.8
            if not state_ok:
                continue
            name_sim = max(_sim(r.get("name", ""), q), _sim(r.get("admin2", ""), q))
            if name_sim < 0.85:
                continue
            score = 2 + name_sim
            score += 0.5 if str(r.get("feature_code", "")).startswith(("ADM2", "PPLA")) else 0
            if score > best_score:
                best, best_score = r, score
        if best:
            break
    if not best:
        return None
    return {"lat": best["latitude"], "lon": best["longitude"], "elevation": best.get("elevation"),
            "geo_label": f"{best['name']}, {best.get('admin2', '')}, {best.get('admin1', '')}"}


def load_crop_stats() -> pd.DataFrame:
    df = pd.read_csv(RAW_DIR / "crop_production_india.csv")
    df["Season"] = df["Season"].str.strip().map(GOV_SEASON_MAP)
    df["State_Name"] = df["State_Name"].str.strip()
    df["District_Name"] = df["District_Name"].str.strip()
    df["Crop"] = df["Crop"].str.strip().replace({"Paddy": "Rice"})
    df = df.dropna(subset=["Season", "Area"])
    df = df[df["Area"] > 0]
    df["yield"] = df["Production"] / df["Area"]
    # aggregate across years: typical area planted and typical yield
    g = df.groupby(["State_Name", "District_Name", "Season", "Crop"])
    stats = g.agg(area=("Area", "mean"), years=("Crop_Year", "nunique"),
                  yield_median=("yield", "median")).reset_index()
    return stats


def main():
    stats = load_crop_stats()
    stats.to_csv(PROCESSED_DIR / "crop_stats.csv", index=False)
    districts = stats[["State_Name", "District_Name"]].drop_duplicates().reset_index(drop=True)
    print(f"{len(stats)} district-season-crop rows, {len(districts)} districts", flush=True)

    out_path = PROCESSED_DIR / "districts.csv"
    rows = []
    for i, d in districts.iterrows():
        row = {"State_Name": d.State_Name, "District_Name": d.District_Name}
        try:
            g = geocode_district(d.District_Name, d.State_Name)
            if g:
                row.update(g)
                row["normals"] = json.dumps(climate_normals(g["lat"], g["lon"]))
                s = soil(g["lat"], g["lon"])
                if s:
                    row.update({"soil_ph": s["phh2o"], "soil_clay": s["clay"], "soil_sand": s["sand"],
                                "soil_soc": s["soc"], "soil_nitrogen": s["nitrogen"]})
        except Exception as e:  # keep going; a rerun retries uncached calls
            print(f"  ! {d.District_Name}: {e}", file=sys.stderr, flush=True)
        rows.append(row)
        if i % 10 == 0:
            pd.DataFrame(rows).to_csv(out_path, index=False)
            ok = sum("soil_ph" in r for r in rows)
            print(f"[{i + 1}/{len(districts)}] {d.District_Name}, {d.State_Name} -> "
                  f"{row.get('geo_label', 'NOT FOUND')} | complete so far: {ok}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"Done: {df['lat'].notna().sum()} geocoded, {df['soil_ph'].notna().sum()} with soil, "
          f"of {len(df)} districts -> {out_path}")


if __name__ == "__main__":
    main()
