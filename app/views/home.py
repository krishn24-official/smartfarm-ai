import streamlit as st

st.title("🌱 SmartFarm")
st.caption("AI assistant for farmers and households: what to grow, when it will rain, "
           "what is wrong with a plant, and whether fruit is fresh.")

c1, c2 = st.columns(2)
with c1:
    st.subheader("🌾 Crop Advisor")
    st.write("Enter a soil test report or just your village/town. SmartFarm pulls soil data "
             "(ISRIC SoilGrids) and local climate (NASA POWER) and recommends the best crops for the season.")
    st.page_link("views/crop_advisor.py", label="Open Crop Advisor", icon="➡️")

    st.subheader("🍃 Leaf Doctor")
    st.write("Upload a photo of a leaf to detect 38 plant/disease classes across 14 crops, with treatment advice.")
    st.page_link("views/leaf_doctor.py", label="Open Leaf Doctor", icon="➡️")
with c2:
    st.subheader("🌦️ Weather Forecast")
    st.write("A 7-day forecast from a model trained on 10 years of weather at *your* location, "
             "with farm actions (when to spray, irrigate, harvest).")
    st.page_link("views/weather.py", label="Open Weather", icon="➡️")

    st.subheader("🍎 Produce Safety Check")
    st.write("Photograph a fruit to check whether it is fresh or spoiled (8 common fruits).")
    st.page_link("views/produce_check.py", label="Open Produce Check", icon="➡️")

st.divider()
st.caption("SmartFarm gives decision support, not a guarantee. Confirm serious crop disease with your "
           "local Krishi Vigyan Kendra / agriculture officer.")
