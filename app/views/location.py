"""Shared location picker (search by place name, remembered across pages)."""
import streamlit as st

from smartfarm.geo import geocode


def location_picker(key: str = "loc") -> dict | None:
    q = st.text_input("Village / town / city", value=st.session_state.get("loc_query", ""),
                      placeholder="e.g. Nashik", key=f"{key}_q")
    if not q:
        return st.session_state.get("location")
    try:
        results = geocode(q)
    except RuntimeError as e:
        st.error(f"Location search failed: {e}")
        return None
    if not results:
        st.warning("No place found. Try a nearby town or district name.")
        return None
    labels = [r["label"] for r in results]
    choice = st.selectbox("Select the right place", labels, key=f"{key}_sel")
    loc = results[labels.index(choice)]
    st.session_state["location"] = loc
    st.session_state["loc_query"] = q
    st.caption(f"📍 {loc['lat']:.3f}, {loc['lon']:.3f}")
    return loc
