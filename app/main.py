"""SmartFarm Streamlit app.  Run:  streamlit run app/main.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="SmartFarm", page_icon="🌱", layout="wide")

pages = [
    st.Page("views/home.py", title="Home", icon="🏠", default=True),
    st.Page("views/crop_advisor.py", title="Crop Advisor", icon="🌾"),
    st.Page("views/weather.py", title="Weather Forecast", icon="🌦️"),
    st.Page("views/leaf_doctor.py", title="Leaf Doctor", icon="🍃"),
    st.Page("views/produce_check.py", title="Produce Safety Check", icon="🍎"),
]
st.navigation(pages).run()
