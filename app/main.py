import streamlit as st

st.set_page_config(page_title="Summit Expedition", page_icon="🔥", layout="wide")

st.title("Summit Expedition — Hackathon Demo")
st.markdown(
    "Placeholder app for **(1) forest-fire risk & spread** and "
    "**(2) wildlife detection (image + audio)**. "
    "Upload a file, then run the placeholder model."
)

st.header("Upload")
uploaded = st.file_uploader(
    "Upload an image, audio file, or data file",
    type=["png", "jpg", "jpeg", "wav", "mp3", "csv", "tif", "tiff"],
)

if uploaded is not None:
    st.success(f"Received: `{uploaded.name}` ({uploaded.size:,} bytes)")

    if uploaded.type.startswith("image/"):
        st.image(uploaded, caption=uploaded.name, use_container_width=True)
    elif uploaded.type.startswith("audio/"):
        st.audio(uploaded)

st.header("Run model")
if st.button("Run model", type="primary"):
    if uploaded is None:
        st.warning("Upload a file first — this is a placeholder, no model is wired up yet.")
    else:
        st.info(f"Placeholder: would run model on `{uploaded.name}` here.")
        st.balloons()
