import streamlit as st
from PIL import Image

from smartfarm import vision
from smartfarm.disease_info import describe

st.title("🍃 Leaf Doctor")
st.caption("Upload or take a photo of a single leaf against a plain background.")

try:
    vision.load("leaf_disease")
except FileNotFoundError as e:
    st.info(f"⏳ {e}  Train it with: `python -m training.train_vision --data data/processed/plantvillage --name leaf_disease`")
    st.stop()

src = st.radio("Image source", ["Upload", "Camera"], horizontal=True)
file = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png"]) if src == "Upload" else st.camera_input("Take a photo")
if not file:
    st.stop()

img = Image.open(file)
c1, c2 = st.columns([1, 2])
c1.image(img, use_container_width=True)
preds = vision.predict("leaf_disease", img, top_k=3)
top = preds[0]
info = describe(top["label"])

with c2:
    if top["confidence"] < 0.6:
        st.warning("Low confidence: the photo may be unclear, or the plant/disease may not be one the "
                   "model knows. Try a closer, well-lit photo of one leaf.")
    st.subheader(f"{info['plant']}: {info['condition']}")
    st.progress(top["confidence"], text=f"Confidence {top['confidence']:.0%}")
    if info["healthy"]:
        st.success("The leaf looks healthy. 🎉")
    else:
        st.markdown(f"**Cause:** {info['cause']}")
        st.markdown(f"**What to do:** {info['treatment']}")
        st.markdown(f"**Prevention:** {info['prevention']}")
    with st.expander("Other possibilities"):
        for p in preds[1:]:
            d = describe(p["label"])
            st.write(f"{d['plant']}: {d['condition']} ({p['confidence']:.0%})")
st.caption("Supported crops: apple, blueberry, cherry, corn, grape, orange, peach, bell pepper, potato, "
           "raspberry, soybean, squash, strawberry, tomato. Always follow local pesticide label instructions.")
