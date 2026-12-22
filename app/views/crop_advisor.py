import streamlit as st

from app.views.location import location_picker
from smartfarm import crop
from smartfarm.config import SEASON_LABELS

st.title("🌾 Crop Advisor")
st.caption("Recommends crops from your location's soil and climate, learned from what 600+ Indian "
           "districts actually grow and harvest (Govt. of India crop statistics).")

try:
    crop.load()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

loc = location_picker("crop")
season = st.selectbox("Season", list(SEASON_LABELS), format_func=SEASON_LABELS.get)
if not loc:
    st.stop()

with st.spinner("Fetching soil (SoilGrids) and climate (NASA POWER) for your location…"):
    try:
        profile = crop.site_profile(loc["lat"], loc["lon"], loc.get("elevation"))
    except RuntimeError as e:
        st.error(f"Could not fetch location data: {e}")
        st.stop()

s = profile["soil"]
overrides = {}
with st.expander("🧪 I have a soil test report (optional, improves accuracy)", expanded=s is None):
    if s is None:
        st.warning("No satellite soil data for this exact spot, so please enter your soil details.")
    c1, c2, c3 = st.columns(3)
    ph = c1.number_input("pH", 3.0, 11.0, float(s["phh2o"]) if s else 7.0, 0.1)
    oc = c2.number_input("Organic carbon (%)", 0.0, 5.0, float(s["soc"]) / 10 if s else 0.5, 0.05)
    tex = c3.selectbox("Soil type", ["(from satellite data)"] + list(crop.TEXTURE),
                       index=0 if s else 2)
    c4, c5, c6 = st.columns(3)
    n = c4.number_input("Available N (kg/ha)", 0.0, 1500.0, 0.0, 10.0, help="0 = not known")
    p = c5.number_input("Available P (kg/ha)", 0.0, 300.0, 0.0, 1.0, help="0 = not known")
    k = c6.number_input("Available K (kg/ha)", 0.0, 1500.0, 0.0, 10.0, help="0 = not known")
    overrides = {"soil_ph": ph, "soil_soc": oc * 10}
    if tex in crop.TEXTURE:
        overrides["soil_clay"], overrides["soil_sand"] = crop.TEXTURE[tex]
    if s is None and tex not in crop.TEXTURE:
        overrides["soil_clay"], overrides["soil_sand"] = crop.TEXTURE["Loamy"]
    if s is None:
        overrides.setdefault("soil_nitrogen", 1.0)

feats = crop.site_features(profile, season, overrides)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Season rain", f"{feats['season_rain_mm']:.0f} mm")
m2.metric("Season temp", f"{feats['season_temp']:.1f} °C")
m3.metric("Soil pH", f"{feats['soil_ph']:.1f}")
m4.metric("Clay / Sand", f"{feats['soil_clay']:.0f}% / {feats['soil_sand']:.0f}%")

st.subheader(f"Recommended for {SEASON_LABELS[season]}")
recs = crop.recommend(feats, season)
if recs["suitability"].max() < 0.3:
    st.info("Few farms in places like yours report crops in this season (some states record most "
            "crops under Kharif or Whole Year), so scores are low. The ranking is still informative. "
            "Also check the other seasons.")
cols = st.columns(3)
for i, r in recs.iterrows():
    with cols[i % 3]:
        with st.container(border=True):
            st.markdown(f"### {r.crop}")
            st.progress(float(r.suitability), text=f"Suitability {r.suitability:.0%}")
            st.caption(f"Expected yield ≈ **{r.expected_yield:.1f} {r.yield_unit}** "
                       f"({r.yield_vs_national:.0%} of the national median)")

tips = crop.fertilizer_advice(n or None, p or None, k or None, overrides.get("soil_ph"))
if tips:
    st.subheader("🧴 Soil & fertiliser advice")
    for t in tips:
        st.markdown(f"- {t}")

label, km, hist = crop.nearby_practice(loc["lat"], loc["lon"], season)
with st.expander(f"👨‍🌾 What farmers in {label} grew in this season ({km:.0f} km away)"):
    if hist.empty:
        st.write("No records for this season.")
    else:
        st.dataframe(hist.rename(columns={"area": "Avg area (ha)", "yield_median": "Typical yield (t/ha; bales/ha for cotton, jute)"})
                     .round(1), hide_index=True)
st.caption("Suitability = how likely this crop is a significant crop in places with your soil and climate. "
           "Water availability matters: with assured irrigation, more water-hungry crops become viable.")
