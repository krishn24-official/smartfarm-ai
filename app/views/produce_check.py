import streamlit as st
from PIL import Image

from smartfarm import vision

st.title("🍎 Produce Safety Check")
st.caption("Photograph one fruit to check whether it is fresh or spoiled. Supported: apple, banana, "
           "grape, guava, jujube (ber), orange, pomegranate, strawberry.")

try:
    vision.load("produce")
except FileNotFoundError as e:
    st.info(f"⏳ {e}  Train it with: `python -m training.train_vision --data data/processed/produce --name produce`")
    st.stop()

src = st.radio("Image source", ["Upload", "Camera"], horizontal=True)
file = st.file_uploader("Photo", type=["jpg", "jpeg", "png"]) if src == "Upload" else st.camera_input("Take a photo")
if not file:
    st.stop()

img = Image.open(file)
c1, c2 = st.columns([1, 2])
c1.image(img, use_container_width=True)
r = vision.produce_check(img)

with c2:
    if r["verdict"] == "spoiled":
        st.error(f"⚠️ Looks SPOILED: {r['fruit']}")
        st.write("Visible rot or mould detected. Do not eat it. Mould can spread invisibly beyond "
                 "the visible spot in soft fruit, so throw the whole piece away.")
    elif r["verdict"] == "inspect":
        st.warning(f"🔍 Probably fresh, but inspect closely: {r['fruit']}")
        st.write("The model sees some possible signs of spoilage. Check for soft spots, mould, "
                 "bad smell or leaking juice before eating.")
    else:
        st.success(f"✅ Looks FRESH: {r['fruit']}")
        st.write("No visible signs of spoilage. Wash well under running water before eating.")
    st.progress(r["p_rotten"], text=f"Spoilage probability {r['p_rotten']:.0%}")

st.info("**What a photo can't tell you:** pesticide residue, artificial ripening (calcium carbide), "
        "wax coating or bacteria such as E. coli are invisible. Buy from trusted sources and wash "
        "produce thoroughly (a soak in water with a little salt or baking soda helps).")
