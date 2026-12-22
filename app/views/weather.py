import pandas as pd
import streamlit as st

from app.views.location import location_picker
from smartfarm import weather

st.title("🌦️ Weather Forecast")
st.caption("A model trained on ~10 years of daily weather at your location predicts the next 7 days.")

loc = location_picker("wx")
if not loc:
    st.stop()

with st.spinner("Training/loading the local forecast model (first time takes ~30 s)…"):
    try:
        fc, hist, bundle = weather.forecast(loc["lat"], loc["lon"])
    except RuntimeError as e:
        st.error(f"Weather data unavailable: {e}")
        st.stop()

st.subheader("Next 7 days")
cols = st.columns(7)
for col, (d, r) in zip(cols, fc.iterrows()):
    icon = "🌧️" if r.rain_prob >= 0.6 else "🌦️" if r.rain_prob >= 0.3 else "☀️"
    col.markdown(f"**{d:%a %d}**<br>{icon}<br>{r.tmax:.0f}° / {r.tmin:.0f}°<br>💧 {r.rain_prob:.0%}",
                 unsafe_allow_html=True)

st.subheader("🚜 Farm actions")
for tip in weather.farm_advice(fc):
    st.markdown(f"- {tip}")

st.subheader("Temperature: recent observations and forecast")
chart = pd.concat([
    hist[["tmax", "tmin"]].rename(columns={"tmax": "Observed max", "tmin": "Observed min"}),
    fc[["tmax", "tmin"]].rename(columns={"tmax": "Forecast max", "tmin": "Forecast min"}),
])
try:
    off = weather.official_forecast(loc["lat"], loc["lon"])
    off = off[off.index > hist.index[-1]].head(7)
    chart = chart.join(off["temperature_2m_max"].rename("Open-Meteo max"), how="outer")
except RuntimeError:
    off = None
st.line_chart(chart)

with st.expander("📊 How accurate is this model? (evaluated on the last 365 days, unseen in training)"):
    m = bundle["metrics"].set_index("horizon")
    show = pd.DataFrame({
        "Max temp MAE (°C)": m["tmax_mae"],
        "Max: persistence": m["tmax_mae_persistence"],
        "Max: climatology": m["tmax_mae_climatology"],
        "Min temp MAE (°C)": m["tmin_mae"],
        "Rain Brier ↓": m["rain_brier"],
        "Rain: climatology": m["rain_brier_climatology"],
        "Rain ROC-AUC": m["rain_auc"],
    }).round(3)
    show.index = [f"Day +{h}" for h in show.index]
    st.dataframe(show)
    st.caption("Lower MAE/Brier is better. Persistence = 'tomorrow equals today'; climatology = "
               "average for that calendar day. Physics-based forecasts (Open-Meteo line) use far more "
               "data, so they remain the reference for serious decisions.")
